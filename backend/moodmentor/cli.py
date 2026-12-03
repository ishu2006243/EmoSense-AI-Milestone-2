
import argparse
import uvicorn


def main():
    parser = argparse.ArgumentParser(
        description="MoodMentor AI - Start the backend server"
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port number"
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable automatic reloading"
    )

    args = parser.parse_args()

    uvicorn.run(
        "main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
