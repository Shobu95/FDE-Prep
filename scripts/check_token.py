"""Get an app-only token for the bank, as the agent will, and print its claims.

    python scripts/check_token.py [scope]       # default: the bank's

Decoded locally rather than pasted into a website: a live token in a browser tab or a
site's logs is a habit worth not forming. Prints only claims, never the token.

If it fails, the error code says which setting is wrong:
    AADSTS7000215 invalid client secret   AGENT_CLIENT_SECRET is the secret's ID, not its Value
    AADSTS500011 resource not found       BANK_AUDIENCE isn't dispute-bank's Application ID URI
    works, but no roles                   admin consent wasn't granted
    iss sts.windows.net/..., ver 1.0      the bank's manifest still issues v1 tokens
"""
import base64
import json
import os
import sys

import msal
from dotenv import load_dotenv

load_dotenv()
app = msal.ConfidentialClientApplication(
    os.environ["AGENT_CLIENT_ID"],
    authority=f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}",
    client_credential=os.environ["AGENT_CLIENT_SECRET"],
)
# A scope argument checks another API's token, e.g. https://graph.microsoft.com/.default
scope = sys.argv[1] if len(sys.argv) > 1 else os.environ["BANK_AUDIENCE"] + "/.default"
result = app.acquire_token_for_client(scopes=[scope])

if "access_token" not in result:
    sys.exit(f"{result.get('error')}: {result.get('error_description')}")

# Read the claims WITHOUT verifying: fine for inspecting, never for authorizing
payload = result["access_token"].split(".")[1]
claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
for k in ("aud", "iss", "roles", "ver", "exp"):
    print(f"{k}: {claims.get(k)}")
