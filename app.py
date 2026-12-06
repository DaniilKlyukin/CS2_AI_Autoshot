from src.ui import AutoshotAppUI


def main():
    app = AutoshotAppUI("config.yaml")
    app.run()


if __name__ == "__main__":
    main()