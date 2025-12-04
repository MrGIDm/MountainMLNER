import spacy

model_custom = "custom_ner_model"
nlp = spacy.load(model_custom)

texts = [
    "We successfully found Mount Everest.",
    "K2 remains one of the most dangerous mountains to climb.",
    "Mont Blanc is the highest peak in Western Europe.",
    "The Andes stretch over seven South American countries.",
    "Aconcagua is the highest mountain outside Asia.",
    "From anywhere Everest looks absolutely breathtaking.",
    "Table Mountain overlooks beautiful Cape Town.",
    "I dream of hiking in the Swiss Alps next summer.",
    "The Himalayas are home to the world's fourteen 8000-meter peaks.",
    "Denali, formerly known as Mount McKinley, towers over Alaska.",
    "The Rocky Mountains offer incredible skiing opportunities.",
    "Climbing Kilimanjaro was the highlight of my Africa trip.",
    "The Dolomites in Italy have unique pink-colored rock at sunset.",
    "Ojos del Salado is the highest volcano on Earth.",
    "The Carpathians run through several Eastern European countries.",
    "Mount Fuji is an iconic symbol of Japan.",
    "The Pyrenees form a natural border between France and Spain.",
    "Elbrus is the highest mountain in Europe if you count the Caucasus.",
    "The Atlas Mountains separate the Mediterranean and Atlantic coasts from the Sahara.",
    "Standing on top of Mount Olympus felt like touching the sky.",
    "The Tian Shan range is stunningly beautiful in autumn.",
    "People often confuse Mount Rainier with a volcano – and they’re right!",
    "Annapurna I is one of the most dangerous 8000ers.",
    "The Ural Mountains are considered the border between Europe and Asia.",
    "I can't wait to see the Northern Lights over the Scandinavian Mountains."
]

print("=== Testing custom MOUNTAIN NER model ===\n")
for i, text in enumerate(texts, 1):
    doc = nlp(text)
    print(f"{i:2d}. Text: {text}")
    if doc.ents:
        print("    Entities found:")
        for ent in doc.ents:
            print(f"     → {ent.text} ({ent.label_}) [{ent.start_char}–{ent.end_char}]")
    else:
        print("    No entities found.")
    print("-" * 80)