"""Windows 下的本地启动入口：切到 SelectorEventLoop 以兼容 psycopg 异步连接。"""

import asyncio
import sys

import uvicorn

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

if __name__ == "__main__":
    # loop="none" 让 uvicorn 使用上面设置的 SelectorEventLoop，而不是默认的 ProactorEventLoop
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True, loop="none")
