from crewai import Task
from tools import yt_channel_tool
from agents import blog_researcher,blog_writer


## If we use asynch_execution = True the agents will work paralelly 

## Research Task
research_task = Task(
    description=(" Identify the video {topic}" \
    "get detailed information about the video from the channel"
    ),
    expected_output=("video URL, channel name, and structured notes summarizing the actual video content.comprehensive 3 paragraphs long report based on the {topic} of video content."),
    tools=[yt_channel_tool],
    agent=blog_researcher,
    async_execution=False
)

writer_task = Task(
    description=("get the info from Youtube channel on topic {topic}"
    ),
    expected_output="Summarise the info from the youtube channel video on the topic {topic} create content for the blog",
    tools=[yt_channel_tool],
    agent=blog_writer,
    async_execution=False,
    output_file="new-blog-post.md" # Example of output
)



