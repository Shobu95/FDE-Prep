"""The bank's side of a dispute: a token, the MCP client, and the gather_evidence node."""
import asyncio
import concurrent.futures
import contextvars
import json
import logging
import os
import threading

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from disputes.state import DisputeState

load_dotenv()   # BANK_URL below is read at import

log = logging.getLogger(__name__)

# The mock bank, a long-running MCP server over streamable HTTP: start it first with
# `python bank/server.py` (127.0.0.1:8000/mcp). Over stdio every dispute spawned a fresh
# server process; now each gather is just HTTP calls to one that's already up.
BANK_URL = os.environ.get("BANK_URL", "http://127.0.0.1:8000/mcp")

# The bank wants an Entra ID app token on every request. Credentials are built on first use,
# not at import: the tests and CI import this module without Entra credentials.
_msal = None
_msal_lock = threading.Lock()
_managed_identity = None


def bank_token() -> str:
    """A current token for the bank. Asked for per MCP session, not once at startup: tokens
    expire after about an hour and this process runs for days. Both credentials cache the
    token and only go back to Entra when it's close to expiring, so asking costs nothing.

    The credential is chosen explicitly, never by DefaultAzureCredential: that tries a chain
    of sources and quietly uses the first that works, your own `az login` included, so the
    agent could reach the bank as you on your laptop and fail only once it's deployed."""
    scope = os.environ["BANK_AUDIENCE"] + "/.default"
    if os.environ.get("USE_MANAGED_IDENTITY"):
        return _managed_identity_token(scope)  # Azure: the platform holds the identity, no secret
    # Local Compose: the dispute-agent registration's client secret, from .env
    global _msal
    with _msal_lock:
        if _msal is None:
            import msal
            _msal = msal.ConfidentialClientApplication(
                os.environ["AGENT_CLIENT_ID"],
                authority=f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}",
                client_credential=os.environ["AGENT_CLIENT_SECRET"],
            )
    result = _msal.acquire_token_for_client(scopes=[scope])
    if "access_token" not in result:
        # The error code only: the description can echo request details into logs and traces
        raise RuntimeError(f"bank token: {result.get('error')}")
    return result["access_token"]


def _managed_identity_token(scope: str) -> str:
    # One credential for the process: its token cache lives on the instance, so a new one per
    # call would go back to the identity endpoint on every dispute.
    global _managed_identity
    with _msal_lock:
        if _managed_identity is None:
            from azure.identity import ManagedIdentityCredential
            # User-assigned (id-dispute-agent), so Azure has to be told which one. It exists
            # apart from the container app, so its access was granted before the first deploy
            _managed_identity = ManagedIdentityCredential(
                client_id=os.environ["AGENT_IDENTITY_CLIENT_ID"])
    try:
        return _managed_identity.get_token(scope).token
    except Exception as e:
        # The class only, as with MSAL's code: azure-identity's messages carry AADSTS text and
        # trace IDs. `from None` keeps them out of the traceback gather_evidence logs.
        raise RuntimeError(f"bank token: managed identity: {type(e).__name__}") from None


def _parse(result) -> dict:
    """MCP tools return a list of content blocks; ours hold one text block of JSON."""
    return json.loads(result[0]["text"])


def run_async(coro):
    """Run a coroutine from sync code, whether or not an event loop is already running.
    Callers like Langfuse's run_experiment (or a notebook, or an async server) run this
    graph inside a loop, where asyncio.run() refuses to start a second one; then the
    coroutine gets its own loop on a worker thread."""
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    # Outside the except block: asyncio.run inside it would chain "no running event loop"
    # onto every error the coroutine raises, burying the real one in tracebacks
    if not in_loop:
        return asyncio.run(coro)                      # no loop: the normal CLI path
    ctx = contextvars.copy_context()                  # carry context (tracing state) into the worker thread
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


async def _gather(transaction_id: str, as_of: str, config: RunnableConfig) -> dict:
    """config is the node's run config: passing it to every tool call puts the calls
    in the dispute's trace (Langfuse callback) instead of leaving them untraced."""
    # A new client per session, so each one carries a current token
    client = MultiServerMCPClient({"bank": {
        # Spelled streamable_http here and streamable-http in the server: the adapter accepts both
        "transport": "streamable_http",
        "url": BANK_URL,
        "headers": {"Authorization": f"Bearer {bank_token()}"},
    }})
    async with client.session("bank") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}

        async def call(name: str, **args) -> dict:
            return _parse(await tools[name].ainvoke(args, config=config))

        txn = await tools["get_transaction"].ainvoke({"transaction_id": transaction_id}, config=config)
        print(type(txn), txn)   # raw shape from the adapter, before parsing
        txn = _parse(txn)
        if "error" in txn:
            return {"error": txn["error"]}

        return {
            "transaction": txn,
            "history": await call("get_card_merchant_history", transaction_id=transaction_id),
            "prior_disputes": await call("get_prior_disputes", card_id=txn["card_id"]),
            "merchant_stats": await call("get_merchant_dispute_stats",
                                         transaction_id=transaction_id, as_of=as_of),
        }


def gather_evidence(state: DisputeState, config: RunnableConfig) -> dict:
    """Pull the transaction and its card/merchant context from the bank.
    as_of is received_at: merchant stats are counted up to when the dispute came in."""
    if not state.get("transaction_id"):
        return {"evidence": {"error": "no transaction_id on the dispute"}}
    try:
        evidence = run_async(_gather(state["transaction_id"], state["received_at"], config))
    except Exception as e:
        # No token, bank down, bank refused us: the evidence is missing, which is not the same
        # as the bank having nothing to say. Recorded as an error, so the checks say
        # "unavailable" and the supervisor sees why, instead of the dispute just failing
        cause = _root_cause(e)
        log.exception("%s: evidence unavailable", state.get("dispute_id"))
        return {"evidence": {"error": f"bank unavailable: {type(cause).__name__}: {str(cause)[:200]}"}}
    return {"evidence": evidence}


def _root_cause(e: BaseException) -> BaseException:
    """MCP's client runs in task groups, so a bank 401 arrives wrapped in ExceptionGroups:
    unwrap to the first real error, which is the one worth showing."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e
