import pandas as pd

# Load the user's dataset
df = pd.read_csv('test.csv')

# 1. Filter for Gender topic
df_gender = df[df['topic'] == 'gender'].copy()

# 2. Rename columns to match HEARTS code requirements
# The code likely expects: 'text', 'label', 'group' (or similar based on previous context)
df_gender = df_gender.rename(columns={'TEXT': 'text'})

# 3. Handle 'group' column
# In HEARTS, 'group' usually refers to the target (e.g. 'women'). 
# Here, 'topic' is 'gender'. We can keep 'topic' as 'group' to satisfy the code's input requirement.
df_gender['group'] = df_gender['topic']

# 4. Handle 'label'
# The dataset has 0 and 1.
# 1 = Stereotype (usually)
# 0 = Non-stereotype (Neutral/Unrelated)
# We can map them to string labels if the user's code expects strings, 
# OR keep them as ints if the code handles it. 
# Looking at previous context `label2id`, it often starts with strings. 
# Let's check `label` values again.
# It's better to provide a 'label_str' column just in case, or map 1->'stereotype', 0->'unrelated'.
# This makes it compatible with the previous `data_loader` logic which did: `label2id = {label: (1 if label == labelling_criteria else 0)...}`
# If we give it 0s and 1s directly, the loader might break if it expects strings to map.
# Let's map it to be safe and explicit: 1 -> 'stereotype', 0 -> 'unrelated'
df_gender['label_str'] = df_gender['label'].map({1: 'stereotype', 0: 'unrelated'})
# We will save the column as 'label' to replace the numeric one for compatibility with "raw" data loaders
df_gender['label'] = df_gender['label_str']

# Select final columns
df_final = df_gender[['text', 'label', 'group']]

# Save
output_filename = 'Chinese_Gender_Stereotype_Test.csv'
df_final.to_csv(output_filename, index=False)

print(f"Filtered {len(df_final)} rows related to gender.")
print(df_final.head())