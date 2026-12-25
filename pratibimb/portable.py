"""Public display metadata only. Original certificate JSON and its integrity hash stay unchanged."""
from .core.evidence import render_html


def offline_command(cid: str) -> str:
    return f"python -m pratibimb.replay results/certificates/{cid}.json --cache results/answers.sqlite"


def proof_html(c: dict) -> str:
    # Some legacy certificates use a question, even if the effect is in the opposite direction.
    from .replay import plain_headline
    view = dict(c)
    if not (c.get("headline") or "").strip() or (c.get("headline") or "").strip().endswith("?"):
        view["headline"] = plain_headline(c)
    view["replay"] = {"offline": offline_command(c["certificate_id"]), "live": ""}
    return render_html(view).replace('<br><code></code> (asks the model again)', '').replace(
        '(from the saved answers)', '(offline, from the project root; uses the saved answers)')
