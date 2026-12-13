from crewai import Agent, LLM
from tools import yt_channel_tool
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from openai import ChatOpenai
load_dotenv()
import os

 ## Agent memory maight require a OpenAI embedding so 
 # if we are using other we should make memory to false

# model = ChatNVIDIA(
#     model=os.getenv("MODEL_NAME"),
#     api_key = os.getenv("NVIDIA_API"),
#     temperature=0.9,
#     top_p=0.90,
#     max_completion_tokens=8192,
#     reasoning_budget=8192,
#     chat_template_kwargs={"enable_thinking":True}
# )

model = LLM(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("NVIDIA_API"),
    base_url="https://integrate.api.nvidia.com/v1",
    custom_openai=True,
    temperature=0.9,
    top_p=0.90,
    max_tokens=8192,
    extra_body={
        "reasoning_budget": 8192,
        "chat_template_kwargs": {
            "enable_thinking": True
        }
    }
)
# openai_model = 

# Create a senior blog Content researcher 
blog_researcher = Agent(
    llm=model,
    role="Blog Researcher from youtube Videos",
    goal="get the relevent video content from the topic {topic} from YT",
    name="Researcer",
    verbose=True,
    memory=True,
    backstory =("Expert in understanding videos in AI Data Science, ML and Gen AI and provide suggestions"),
    tools=[yt_channel_tool],
    allow_delegation=True,
    max_iter=10
)

## creating sr Blog writer agent

blog_writer = Agent(
    llm=model,
    role="Blog Writer",
    goal="Narrate compelling tech stories about the video {topic} from the YT",
    name="Content Writer",
    verbose=True,
    memory=True,
    backstory =("With a flair for simplifying complex topics, you craft"
    "engaging narratives that captivativate and educate, bringing new"
    "discoveries to light in an accessible manner"),
    tools=[],
    allow_delegation=False
)


