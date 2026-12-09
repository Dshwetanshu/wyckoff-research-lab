"""Check that the models load and a question gets answered while Hugging Face is unreachable.

Every network lookup of huggingface.co / hf.co in this process is blocked (and counted) before the
backend is imported. Groq stays reachable, so ask() still works. The models must already be in models/.

Run from the project folder:  python -m tests.test_offline
"""
import socket
import time

BLOCKED_HOSTS = ("huggingface.co", "hf.co")   # also blocks subdomains such as cdn-lfs.huggingface.co
blocked_attempts = []
_real_getaddrinfo = socket.getaddrinfo


def getaddrinfo_without_hugging_face(host, *args, **kwargs):
    """Like socket.getaddrinfo, but every Hugging Face host fails as if the network were down."""
    name = host.decode() if isinstance(host, bytes) else str(host)
    if any(name == h or name.endswith("." + h) for h in BLOCKED_HOSTS):
        blocked_attempts.append(name)
        raise socket.gaierror(socket.EAI_NONAME, f"{name} blocked by test_offline")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = getaddrinfo_without_hugging_face

# Import the backend only after the block is in place
from rag.chatbot import ask, warm_up  # noqa: E402


def main():
    t0 = time.time()
    seconds = warm_up()
    print(f"warm_up() with Hugging Face blocked: {seconds:.1f} s")

    t0 = time.time()
    result = ask("What is a spring in the Wyckoff method?", log=False)
    print(f"ask(): {time.time() - t0:.1f} s -> mode {result['mode']} | answer: {result['answer'][:100]}...")
    print(f"Hugging Face lookups attempted: {len(blocked_attempts)} {sorted(set(blocked_attempts))}")

    assert result["mode"] == "dataset" and result["answer"].strip()
    assert not blocked_attempts, "loading should not contact Hugging Face once the models are downloaded"
    print("test_offline: all checks passed")


if __name__ == "__main__":
    main()
