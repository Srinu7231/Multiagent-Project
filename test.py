
import inspect
import importlib
from crewai_tools import YoutubeChannelSearchTool

print("=" * 60)
print("1. CLASS INFORMATION")
print("=" * 60)

print("Class:", YoutubeChannelSearchTool)
print("Module:", YoutubeChannelSearchTool.__module__)
print("File:", inspect.getfile(YoutubeChannelSearchTool))

print("\n" + "=" * 60)
print("2. CONSTRUCTOR SIGNATURE")
print("=" * 60)

print(inspect.signature(YoutubeChannelSearchTool.__init__))

print("\n" + "=" * 60)
print("3. CLASS METHODS")
print("=" * 60)

for name, member in inspect.getmembers(YoutubeChannelSearchTool):
    if callable(member) and not name.startswith("__"):
        try:
            print(name, inspect.signature(member))
        except (ValueError, TypeError):
            print(name)

print("\n" + "=" * 60)
print("4. COMPLETE CLASS SOURCE")
print("=" * 60)

print(inspect.getsource(YoutubeChannelSearchTool))

print("\n" + "=" * 60)
print("5. INHERITANCE HIERARCHY")
print("=" * 60)

for cls in YoutubeChannelSearchTool.__mro__:
    print("\nCLASS:", cls.__name__)
    try:
        print(inspect.getsource(cls))
    except (OSError, TypeError):
        print("Source unavailable")

print("\n" + "=" * 60)
print("6. PYDANTIC MODEL FIELDS")
print("=" * 60)

for name, field in YoutubeChannelSearchTool.model_fields.items():
    print(
        name,
        "| Type:", field.annotation,
        "| Default:", field.default
    )
