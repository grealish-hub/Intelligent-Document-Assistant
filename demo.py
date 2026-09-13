from contextlib import contextmanager

@contextmanager
def my_ctx():
    print("进入")
    try:
        yield "资源"
    finally:
        print("退出")

with my_ctx() as x:
    print("执行", x)