"""Read a prediction request from JSON and write a portable JSON response."""
import argparse,json,sys
from pathlib import Path
from .model import RoomGAM, InputError


def main():
    parser=argparse.ArgumentParser(description="Predict room PIR from light and time")
    parser.add_argument("request",type=Path,help="JSON request file")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    try:
        payload=json.loads(args.request.read_text())
        if not isinstance(payload,dict) or set(payload)-{"light","timestamp","grid"}:
            raise InputError("Request fields are light, timestamp and grid")
        result=RoomGAM().predict(payload["light"],payload.get("timestamp"),payload.get("grid","cells"))
    except (InputError,KeyError,json.JSONDecodeError) as exc:
        parser.error(str(exc))
    output=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(output)
    else:
        sys.stdout.write(output)


if __name__=="__main__":main()
