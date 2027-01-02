# Mohamed Taha MultiModals

[Practical exercises](TPS/) · [MaintDoc project](maintdoc/) · [Full installation and demo guide](maintdoc/MaintDoc-Guide.md)

MaintDoc searches maintenance manuals, interprets photos, cites its sources and can prepare a ticket for human approval

## Try the HX-100 demo

From the repository root with Python 3.12 installed

```bash
cd maintdoc
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements_part4.txt
python launch.py 1
```

- **ollama** runs locally by default — install [the models and OCR tools](maintdoc/MaintDoc-Guide.md#1--install-once) first
- **openai** uses your own OpenAI API key — enter it at the hidden Terminal prompt — charges may apply and processed text and images go to OpenAI

The default dashboards and Discord service run without PyTorch — for optional features, install only the extra packages you need

| Feature | Extra command |
|---|---|
| Part 2 training and evaluation | `python -m pip install -r requirements_part2.txt` |
| Local CLIP and BLIP profile | `python -m pip install -r requirements_clip.txt` |

Open **Ajouter des manuels**, index [the demo PDF](maintdoc/demo_hx100/HX100-demo.pdf) as HX-100, select the [panel photo](maintdoc/demo_hx100/panneau.png) and ask **Que signifie le voyant orange ?**

Disable OCR in the upload panel if Tesseract is missing — the sample contains selectable text

Each provider has its own index — restart with the same choice for the dashboards and Discord API and index the manual once per provider

Keep keys out of Git and Discord — the person hosting the bot chooses and pays for its AI provider

The demo uses fictional equipment and does not control machinery
