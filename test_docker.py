from pymilvus import connections, utility
connections.connect(uri="http://localhost:19530")
print("已连接到 Milvus！", utility.list_collections())
