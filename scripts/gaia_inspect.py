"""
Inspect the GAIA dataset
python -m scripts.gaia_inspect

df['Level'].value_counts()
       count  proportion
Level                   
1         53        0.32
2         86        0.52
3         26        0.16

Tool usage at task level (proportion of tasks using each tool):

Total tasks: 165

Tool usage by task level:

Top 15 tools for each level by task proportion:
Top 15 tools by task usage:
                    Tool_Cleaned  tasks_using_tool  task_proportion
31                   web_browser               120             0.73
25                 search_engine               114             0.69
32                     wikipedia                48             0.29
7                     calculator                43             0.26
10               computer_vision                31             0.19
18               microsoft_excel                18             0.11
21                    pdf_reader                16             0.10
30                         video                 9             0.05
12                          file                 7             0.04
20                          none                 7             0.04
23                        python                 5             0.03
3                          audio                 4             0.02
2                          arxiv                 3             0.02
29  unlambda compiler (optional)                 1             0.01
28     text processing/diff tool                 1             0.01

Tool usage by task level:

Top 15 tools for each level by task proportion:

Level 1:
   Level                         Tool_Cleaned  tasks_using_tool  total_tasks  task_proportion
16     1                          web_browser                28           53             0.53
12     1                        search_engine                27           53             0.51
17     1                            wikipedia                 9           53             0.17
2      1                           calculator                 8           53             0.15
7      1                                 none                 7           53             0.13
3      1                      computer_vision                 4           53             0.08
1      1                                audio                 3           53             0.06
6      1                      microsoft_excel                 3           53             0.06
15     1                                video                 3           53             0.06
4      1                                 file                 2           53             0.04
8      1                           pdf_reader                 2           53             0.04
0      1  access to academic journal websites                 1           53             0.02
5      1                             markdown                 1           53             0.02
9      1                    powerpoint viewer                 1           53             0.02
10     1                               python                 1           53             0.02


Level 2:
   Level                                     Tool_Cleaned  tasks_using_tool  total_tasks  task_proportion
42     2                                      web_browser                67           86             0.78
37     2                                    search_engine                63           86             0.73
43     2                                        wikipedia                30           86             0.35
25     2                                       calculator                25           86             0.29
28     2                                  computer_vision                20           86             0.23
33     2                                  microsoft_excel                10           86             0.12
35     2                                       pdf_reader                 9           86             0.10
36     2                                           python                 3           86             0.03
41     2                                            video                 3           86             0.03
21     2                                            arxiv                 2           86             0.02
30     2                                             file                 2           86             0.02
20     2  access to the internet archive, web.archive.org                 1           86             0.01
22     2             bablyonian cuniform -> arabic legend                 1           86             0.01
23     2                                   bass note data                 1           86             0.01
24     2                                     c++ compiler                 1           86             0.01


Level 3:
   Level             Tool_Cleaned  tasks_using_tool  total_tasks  task_proportion
56     3              web_browser                25           26             0.96
54     3            search_engine                24           26             0.92
46     3               calculator                10           26             0.38
57     3                wikipedia                 9           26             0.35
47     3          computer_vision                 7           26             0.27
51     3          microsoft_excel                 5           26             0.19
52     3               pdf_reader                 5           26             0.19
48     3                     file                 3           26             0.12
55     3                    video                 3           26             0.12
50     3              google_maps                 2           26             0.08
44     3                    arxiv                 1           26             0.04
45     3                    audio                 1           26             0.04
49     3  google translate access                 1           26             0.04
53     3                   python                 1           26             0.04


Number of questions in each level (TEST set):
Level 1: 93 tasks (0.31)
Level 2: 159 tasks (0.53)
Level 3: 49 tasks (0.16)

Total TEST tasks: 301
YAML file generated at docs/gaia-test.yaml with 301 tasks
"""
import os
import pandas as pd
import pprint
import re

# Import the dataset loader and tools from our new modules
from gaia.dataset import load_dataset
from gaia.dataset.tools import extract_tools_from_dataframe, explode_tools_dataframe

SET = "validation"

# Load the dataset using our new module
ds = load_dataset(split=SET)

# I want to know "Level" breakdown
# and "Tools" breakdown, overall and by Level

print("\ndf.head()")
pprint.pprint(ds.head())
print("\ndf.columns")
print(ds.columns)

ds = ds.sort_values(by="Level")

print("\ndf['Level'].value_counts()")
level_counts = ds["Level"].value_counts(sort=False)
level_pcts = ds["Level"].value_counts(normalize=True, sort=False).round(2)
level_stats = pd.DataFrame({'count': level_counts, 'proportion': level_pcts})
pprint.pprint(level_stats)

# Extract tools using the new tools module
ds = extract_tools_from_dataframe(ds)
exploded_df = explode_tools_dataframe(ds)

# MODIFICATION: Add task-level tool usage statistics
print("\nTool usage at task level (proportion of tasks using each tool):")
# Create a task-tool matrix that shows which tasks use which tools (without duplicates)
# We need to use the task identifier, not just the Level
task_tool_matrix = exploded_df[['task_id', 'Level', 'Tool_Cleaned']].drop_duplicates()

# Count total number of tasks
total_tasks = len(ds['task_id'].unique())
print(f"\nTotal tasks: {total_tasks}")

# Count how many tasks use each tool
overall_tool_usage = task_tool_matrix.groupby('Tool_Cleaned').size().reset_index(name='tasks_using_tool') # type: ignore
overall_tool_usage['task_proportion'] = (overall_tool_usage['tasks_using_tool'] / total_tasks).round(2)
overall_tool_usage = overall_tool_usage.sort_values('task_proportion', ascending=False)

n = 15

print(f"\nTop {n} tools by task usage:")
print(overall_tool_usage.head(n))

# Tool usage by task level
print("\nTool usage by task level:")
# First count tasks by tool and level - using id to properly count unique tasks
level_tool_tasks = task_tool_matrix.groupby(['Level', 'Tool_Cleaned'])['task_id'].nunique().reset_index(name='tasks_using_tool')  # type: ignore

# Get task counts by level
task_counts = ds.groupby('Level')['task_id'].nunique().reset_index(name='total_tasks')  # type: ignore

# Merge to calculate proportions
task_level_tool_usage = level_tool_tasks.merge(task_counts, on='Level')
task_level_tool_usage['task_proportion'] = (task_level_tool_usage['tasks_using_tool'] / task_level_tool_usage['total_tasks']).round(2)
task_level_tool_usage = task_level_tool_usage.sort_values(by=['Level', 'task_proportion'], ascending=[True, False])

# Get top n tools for each level

print(f"\nTop {n} tools for each level by task proportion:")
top_n_by_level = task_level_tool_usage.groupby('Level').head(n)
for level, group in top_n_by_level.groupby('Level'):
    print(f"\nLevel {level}:")
    pprint.pprint(group)
    print()


print("skipping create test yaml. exiting.")
import sys
sys.exit()


# Print stats for the TEST set
print("\n\n=== TEST SET STATISTICS ===")
test_ds = load_dataset(split="test", as_dataframe=True)

# Number of questions in each level
test_level_counts = test_ds['Level'].value_counts().sort_index()
test_level_proportions = test_ds['Level'].value_counts(normalize=True).sort_index().round(2)

print("\nNumber of questions in each level (TEST set):")
for level, count in test_level_counts.items():
    proportion = test_level_proportions[level]
    print(f"Level {level}: {count} tasks ({proportion:.2f})")

print(f"\nTotal TEST tasks: {len(test_ds)}")


# Generate YAML for all test questions, sorted by level
import yaml
import os

# Sort the test dataset by Level
sorted_test_ds = test_ds.sort_values(by='Level')

# Create a list of dictionaries for the YAML
yaml_data = []
for _, row in sorted_test_ds.iterrows():
    yaml_data.append(row.to_dict())

# Ensure the docs directory exists
os.makedirs('docs', exist_ok=True)

# Write the YAML file
with open('docs/gaia-test.yaml', 'w') as yaml_file:
    yaml.dump(yaml_data, yaml_file, default_flow_style=False, sort_keys=False)

print(f"YAML file generated at docs/gaia-test.yaml with {len(yaml_data)} tasks")
