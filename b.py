from gradio_client import Client

client = Client("Ghost2513/openai-gpt-oss-20b")
result = client.predict(
		message="Hello!!",
		api_name="/chat"
)
print(result)