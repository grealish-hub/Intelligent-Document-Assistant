from app.models import get_chat_model


response = get_chat_model().invoke("你好")
print(response)
