
import pandas as pd
import numpy as np
from scipy.stats import chi2
import os


exptal_df = pd.read_csv("https://raw.githubusercontent.com/wmy20030619/BCAI4/main/exptal%20data%202022.csv")
questions_df = pd.read_csv("https://raw.githubusercontent.com/wmy20030619/BCAI4/main/questions_options_scores.csv")
mapping_df = pd.read_csv("https://raw.githubusercontent.com/wmy20030619/BCAI4/main/answer_word_mapping.csv")


answer_to_word = dict(zip(mapping_df['Answer'], mapping_df['Word']))
exptal_df['Word'] = exptal_df['Answer'].map(answer_to_word)


question_scores = {}
for _, row in questions_df.iterrows():
    qid = row['Question_ID']
    options = {
        row['Option_1']: row['Score_1'],
        row['Option_2']: row['Score_2'],
        row['Option_3']: row['Score_3'],
        row['Option_4']: row['Score_4']
    }
    question_scores[qid] = options


def map_choice(qid):
    options = question_scores[qid]
    return max(options, key=options.get)

def mle_choice(user_id, qid, history):
    if history.empty:
        return map_choice(qid)
    avg_scores = history.groupby('Word')['Score'].mean()
    if avg_scores.empty:
        return map_choice(qid)
    best_word = avg_scores.idxmax()
    options = question_scores[qid]
    if best_word in options:
        return best_word
    return max(options, key=options.get)

def bayesian_choice(user_id, qid, history, prior_weight=1):

    prior = exptal_df[(exptal_df['User ID'] == user_id) & (exptal_df['Question ID'] <= 20)]
    prior_scores = prior.groupby('Word')['Score'].mean().to_dict()
    options = question_scores[qid]
    expected_scores = {}
    for word, score in options.items():
        prior_score = prior_scores.get(word, 2.5) 

        if not history.empty and 'Word' in history.columns:
            history_scores = history[history['Word'] == word]['Score']
            if len(history_scores) > 0:
                likelihood = history_scores.mean()
            else:
                likelihood = score  
        else:
            likelihood = score
        expected = (prior_weight * prior_score + likelihood) / (prior_weight + 1)
        expected_scores[word] = expected
    return max(expected_scores, key=expected_scores.get)


users = exptal_df['User ID'].unique()
results = []

for user in users:
    user_data = exptal_df[exptal_df['User ID'] == user]
    test_data = user_data[user_data['Question ID'] >= 21].copy()
    test_data = test_data[test_data['Score'] != -1]  
    
    test_data = test_data.sort_values('Question ID')
    history = pd.DataFrame(columns=['Word', 'Score']) 
    
    map_matches = 0
    mle_matches = 0
    bayesian_matches = 0
    total = len(test_data)
    
    for idx, row in test_data.iterrows():
        qid = row['Question ID']
        actual_word = row['Word']
        actual_score = row['Score']
        
        # MAP
        map_word = map_choice(qid)
        if actual_word == map_word:
            map_matches += 1
        
        # MLE
        mle_word = mle_choice(user, qid, history)
        if actual_word == mle_word:
            mle_matches += 1
        
        # Bayesian
        bayesian_word = bayesian_choice(user, qid, history, prior_weight=1)
        if actual_word == bayesian_word:
            bayesian_matches += 1
        
        new_record = pd.DataFrame([{
            'Word': actual_word,
            'Score': actual_score
        }])
        history = pd.concat([history, new_record], ignore_index=True)
    

    map_rate = map_matches / total if total > 0 else 0
    mle_rate = mle_matches / total if total > 0 else 0
    bayesian_rate = bayesian_matches / total if total > 0 else 0
    

    random_rate = 0.25
    

    strategies = {
        'MAP': map_rate,
        'MLE': mle_rate,
        'Bayesian': bayesian_rate,
        'Random': random_rate
    }
    
    best_strategy = max(strategies, key=strategies.get)
    confidence = strategies[best_strategy]
    

    if confidence < 0.3:  
        best_strategy = 'Uncertain'
        confidence = 0.0
    
    results.append({
        'User ID': user,
        'Strategy': best_strategy,
        'Confidence': round(confidence, 3),
        'MAP_Matches': map_matches,
        'MLE_Matches': mle_matches,
        'Bayesian_Matches': bayesian_matches,
        'Total_Questions': total,
        'MAP_Rate': round(map_rate, 3),
        'MLE_Rate': round(mle_rate, 3),
        'Bayesian_Rate': round(bayesian_rate, 3)
    })


results_df = pd.DataFrame(results)
print("User strategy analysis results:")
print("=" * 80)
print(results_df.to_string(index=False))


print("\nStrategy distribution statistics:")
print("=" * 40)
strategy_counts = results_df['Strategy'].value_counts()
for strategy, count in strategy_counts.items():
    print(f"{strategy}: {count} users")

results_df.to_csv("user_strategy_analysis_2022.csv", index=False)

file_path = os.path.join(os.getcwd(), "user_strategy_analysis_2022.csv")
results_df.to_csv(file_path, index=False)
print(f"file saved to: {file_path}")