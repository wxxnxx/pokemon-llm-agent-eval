"""Gemini API 연결만 따로 확인한다 (툴, 에이전트 없이 모델 한 번 호출).

실행: python diag_llm.py
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
print(f".env 파일 존재: {env_path.is_file()}  ({env_path})")
if env_path.is_file():
    raw = env_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    print(f".env 앞부분 BOM 여부: {has_bom}")
    print(f".env 줄 이름들: {[l.split('=')[0] for l in raw.decode('utf-8-sig').splitlines() if '=' in l]}")

load_dotenv(env_path, encoding="utf-8-sig", override=True)
key = os.getenv("GOOGLE_API_KEY", "")
model = os.getenv("MODEL", "")
print(f"GOOGLE_API_KEY 읽힘: {bool(key)}  (길이 {len(key)}, 앞 4자리 {key[:4]!r})")
print(f"MODEL: {model!r}")

from langchain_google_genai import ChatGoogleGenerativeAI

for name in [model.split(":", 1)[-1] or "gemini-3.8-flash", "gemini-3.1-flash-lite"]:
    print(f"\n[{name}] 호출 중... (최대 30초)", flush=True)
    t0 = time.perf_counter()
    try:
        llm = ChatGoogleGenerativeAI(model=name, google_api_key=key, max_retries=0, timeout=30)
        out = llm.invoke("한 단어로 답해: 1+1은?")
        print(f"  성공 {time.perf_counter() - t0:.1f}초 → {str(out.content)[:80]!r}")
        usage = getattr(out, "usage_metadata", None)
        if usage:
            print(f"  토큰: 입력 {usage.get('input_tokens')} / 출력 {usage.get('output_tokens')}")
    except Exception as e:
        print(f"  실패 {time.perf_counter() - t0:.1f}초 → {type(e).__name__}: {str(e)[:400]}")
