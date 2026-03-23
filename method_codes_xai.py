# explainable AI toxicity detection, final assignment
# jasper wemmenhove | s1151339


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

# load model
# using unitary/toxic-bert pretrained on the dataset
# no training needed it downloads automatically

# loading the model
tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
model = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert", output_attentions=True)  # for the attention map XAI method)
model.eval()


# these are example comments, where one is obviously toxic, one is on the edge of toxic or not and one is totally not toxic
comments = ["You are a complete idiot and I hope you get hurt.", "I disagree with your opinion, it seems quite wrong.", "Thank you for sharing this, I found it very helpful."]



# prediction function (lime method needs this format)
# takes a list of texts and returns the probabilities
def predict(texts):
    inputs = tok(texts, padding=True, truncation=True, return_tensors="pt") #token the inputs
    
    # get model predictions without tracking gradients to save memory
    with torch.no_grad():
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        
    # apply sigmoid to get probabilities between 0 and 1
    probabilities = torch.sigmoid(out.logits)
    
    results = []


    # loop through probabilities
    for prob in probabilities:
        # get toxic score
        toxic_score = prob[0].item() 
        not_toxic_score = 1.0 - toxic_score
        results.append([not_toxic_score, toxic_score])
    return np.array(results)

# quick check to see the actual scores
print("\ntoxicity scores:")
preds = predict(comments)
i = 0 
for c in comments:
    print(f"{i+1}: {round(preds[i][1] * 100, 1)}% toxic")
    i = i + 1



# method 1 lime
# modifies text and checks pred changes (where words that change the pred the most are also most important)

explainer = LimeTextExplainer(class_names=["not toxic", "toxic"])

i = 0
for c in comments:
    print(f"\n{i+1}: {c}")

    exp = explainer.explain_instance(
        c,
        predict,
        num_features=8,   # top 8 most important words
        num_samples=300,  # create this many modified versions
        labels=(1,)       # explanation for the first statement (which we know is toxic)
    )



    # extract the scores
    scores = exp.as_list(label=1)
    
    # empty lists for plotting
    words = []
    vals = []
    colors = []
    
    # loop through the scores
    for item in scores:
        word = item[0]
        value = item[1]
        
        words.append(word)
        vals.append(value)
        
        if value > 0:
            colors.append("red") # for toxic
        else:
            colors.append("green") # for non-toxic


    # create the plot for comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(words, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("lime score  (red = toxic and green = not toxic)")
    ax.set_title(f"lime {i+1}\n'{c}'")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"lime_{i+1}.png", dpi=150) # save it as png (because i dont know how they show it in jupyter notebook so i just save it)
    plt.close()
    i = i + 1

# method 2 attention maps
# look at cls for final prediction
# look at cls for final prediction
i = 0
for c in comments:
    print(f"\n{i+1}: {c}")

    inputs = tok(c, return_tensors="pt", truncation=True)
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)

    # grab the last layer
    last_layer_attention = out.attentions[-1]
    
    # get attention for the item
    item_attention = last_layer_attention[0]
    
    attn = item_attention.mean(dim=0).detach().numpy() # take average

    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])
    cls_attn = attn[0]

    # empty lists for clean data
    clean_tok = []
    clean_val = []
    
    # loop through tokens and filter special ones out
    index = 0
    for t in tokens:
        if t != "[CLS]" and t != "[SEP]":
            clean_tok.append(t)
            
            # convert to float
            score = float(cls_attn[index])
            clean_val.append(score)
            
        index = index + 1

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # create chart for later explanation/comparison
    axes[0].bar(range(len(clean_tok)), clean_val, color="blue")
    axes[0].set_xticks(range(len(clean_tok)))
    axes[0].set_xticklabels(clean_tok, rotation=45, ha="right", fontsize=9)
    axes[0].set_ylabel("attention score")
    axes[0].set_title(f"cls attention {i+1}")

    # create heatmap
    sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens,
                cmap="YlOrRd", ax=axes[1])
    axes[1].set_title(f"full attention heatmap {i+1}")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0,  labelsize=8)

    fig.suptitle(f"attention map {i+1}\n'{c}'", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"attention_{i+1}.png", dpi=150) #again save so i can use it in my report and check the outcomes
    plt.close()
    i = i + 1