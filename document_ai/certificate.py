"""Render a printable certificate only after a human confirms extracted data."""

from html import escape


def render_certificate(name: str, training: str, date: str, hours: float) -> str:
    safe = [escape(value.strip()) for value in (name, training, date)]
    safe_hours = escape(f"{hours:g}")
    return f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><title>Attestation de formation</title>
<style>
body{{font-family:Georgia,serif;background:#f4f1eb;color:#172330;margin:0;padding:48px}}
main{{max-width:900px;margin:auto;background:white;border:8px double #315b70;padding:72px;text-align:center}}
h1{{font-size:36px;letter-spacing:.08em}} .name{{font-size:32px;font-weight:bold;margin:36px}}
.rule{{width:120px;border-top:2px solid #c78f3d;margin:30px auto}}
</style><main><p>ATTESTATION DE FORMATION</p><h1>Certificat de participation</h1>
<div class="rule"></div><p>Nous attestons que</p><div class="name">{safe[0]}</div>
<p>a suivi la formation</p><h2>{safe[1]}</h2>
<p>le {safe[2]} · durée : {safe_hours} heures</p>
<div class="rule"></div><p>Signature de l’organisateur</p></main></html>"""
