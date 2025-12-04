import spacy
import json
import random
from spacy.util import minibatch, compounding
from spacy.training.example import Example
from pathlib import Path

with open("mountains_clean.json", encoding="utf-8") as f:
    train_data = json.load(f)


nlp = spacy.load("en_core_web_md")

if "ner" not in nlp.pipe_names:
    ner = nlp.add_pipe("ner")
else:
    ner = nlp.get_pipe("ner")

ner.add_label("MOUNTAIN")

other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]

with nlp.disable_pipes(*other_pipes):
    nlp.initialize()
    epochs = 40
    best_loss = float('inf')
    patience = 5
    no_improve = 0

    for epoch in range(epochs):  # Training loop
        random.shuffle(train_data)
        losses = {}
        batches = minibatch(train_data, size=compounding(4., 32., 1.001))

        for batch in batches:  # Batch processing
            examples = [Example.from_dict(nlp.make_doc(item["text"]),
                                          {"entities": item["entities"]}) for item in batch]
            nlp.update(examples, drop=0.3, losses=losses)

        train_loss = losses.get('ner', 0)
        print(f"Epoch {epoch + 1:2d} | Loss: {train_loss:.4f}")

        if train_loss < best_loss:
            best_loss = train_loss
            no_improve = 0
            nlp.to_disk("custom_ner_model")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stop at epoch {epoch + 1}")
                break

print(f"Training finished → best loss: {best_loss:.4f}")