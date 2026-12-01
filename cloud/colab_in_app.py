"""Serve the official Colab MCP with an in-app pairing link for this project's notebook."""
from urllib.parse import urlencode
import webbrowser

from colab_mcp import main, mcp
from colab_mcp.session import FE_CONNECTED_KEY, PROXY_PORT_KEY, PROXY_TOKEN_KEY
from fastmcp.dependencies import CurrentContext
from fastmcp.server.context import Context

NOTEBOOK = "https://colab.research.google.com/drive/129236xr15LI2G2ICSi4KTmnU5C__7OoE"
ACCOUNT = "leige.tkr@gmail.com"


class InAppOnly(webbrowser.BaseBrowser):
    def open(self, url, new=0, autoraise=True):
        raise webbrowser.Error("Use get_project_colab_link and open it in the existing in-app Colab tab.")


@mcp.tool
def get_project_colab_link(ctx: Context = CurrentContext()) -> dict:
    """Return this session's notebook URL for the in-app browser, or confirm it is already connected."""
    if ctx.get_state(FE_CONNECTED_KEY):
        return {"connected": True}
    fragment = urlencode({"mcpProxyToken": ctx.get_state(PROXY_TOKEN_KEY),
                          "mcpProxyPort": ctx.get_state(PROXY_PORT_KEY)})
    return {"connected": False, "url": f"{NOTEBOOK}?{urlencode({'authuser': ACCOUNT})}#{fragment}"}


if __name__ == "__main__":
    webbrowser.register("project-in-app", None, InAppOnly(), preferred=True)
    main()
