from crewai_tools import YoutubeChannelSearchTool
from nvidia_embedding_adapter import NVIDAIEmbeddingAdapter
import os

yt_channel_tool = YoutubeChannelSearchTool(
    config={
        "embedding_model":{
            "provider":"custom",
            "config":{
                "embedding_callable":NVIDAIEmbeddingAdapter,
                "model":os.getenv("EMBEDDING_MODEL"),
                "nvidia_api_key":os.getenv("NVIDIA_API")
            }

        }
    }
)





