"""Start SmartFood AI.

  python run.py          -> this computer only   (http://127.0.0.1:5000, debug mode)
  python run.py --lan    -> also your phone on the same Wi-Fi (debug OFF for safety)
  python run.py --lan --port 8000
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # read .env before the config is imported

from app import create_app, start_scheduler  # noqa: E402
from app.services import food_classifier  # noqa: E402

app = create_app()


def main():
    lan = "--lan" in sys.argv
    port = 5000
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])

    # The interactive debugger must never be reachable from other devices.
    debug = not lan
    host = "0.0.0.0" if lan else "127.0.0.1"
    app.config["LAN_MODE"] = lan
    app.config["PORT"] = port

    # With the debug reloader Flask runs this file twice; only the child process
    # (WERKZEUG_RUN_MAIN=true) serves requests, so start the scheduler there.
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        start_scheduler(app)
        # Load the food recognition model in the background now, instead of
        # making the first "Add food" or "Recognise food" click wait for it.
        food_classifier.warm_up(app.config["MODEL_DIR"])

    if lan and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        from app.net import lan_url, print_qr
        url = lan_url(port)
        print("\n" + "=" * 60)
        print(" SmartFood AI - reseau local (Wi-Fi)")
        print(f"   Sur ce PC   : http://127.0.0.1:{port}/")
        if url:
            print(f"   Sur l'iPhone: {url}")
            print("   (meme Wi-Fi ; scanne le QR code avec l'appareil photo)")
            print_qr(url)
        else:
            print("   Adresse reseau introuvable : ce PC est-il connecte au Wi-Fi ?")
        print("   Windows : autorise Python dans le pare-feu (reseaux prives).")
        print("=" * 60 + "\n")

    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()
