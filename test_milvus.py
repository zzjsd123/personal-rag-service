import os
from dotenv import load_dotenv
from pymilvus import MilvusClient

load_dotenv()
client = MilvusClient(uri=os.environ["MILVUS_URI"], token=os.environ["MILVUS_TOKEN"])
print("连接成功！当前已有集合：", client.list_collections())