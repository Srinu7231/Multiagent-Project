from crewai import Crew, Process
from tools import yt_channel_tool
from agents import blog_writer, blog_researcher
from tasks import research_task,writer_task


crew = Crew(
    agents=[blog_writer,blog_researcher],
    tasks=[research_task, writer_task],
    Process=Process.sequential, # by default it will be sequential task
    memory=True,
    cache=True,
    max_rpm=100,
    share_crew=True,
)

# Start the task execution proces with enhanced feedback

results = crew.kickoff(inputs={'topic':"Attention mechanism in Transformers"})
print(results)
