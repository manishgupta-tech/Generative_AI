import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.utils import to_categorical

with open("dataset.txt","r",encoding="utf8") as file:
    text=file.read().lower()

print("Dataset Loaded")

tokenizer=Tokenizer()

tokenizer.fit_on_texts([text])

total_words=len(tokenizer.word_index)+1

print("Vocabulary Size:",total_words)


input_sequences=[]

for line in text.split("\n"):

    token_list=tokenizer.texts_to_sequences([line])[0]

    for i in range(1,len(token_list)):

        seq=token_list[:i+1]

        input_sequences.append(seq)


max_len=max(
    [len(x) for x in input_sequences]
)

input_sequences=np.array(
pad_sequences(
input_sequences,
maxlen=max_len,
padding="pre"
)
)

X=input_sequences[:,:-1]
y=input_sequences[:,-1]
y=to_categorical(
y,
num_classes=total_words
)

print("Data Prepared")


model=Sequential()

model.add(
Embedding(
total_words,
100,
input_length=max_len-1
)
)

model.add(
LSTM(100)
)

model.add(
Dense(
total_words,
activation='softmax'
)
)

model.compile(
loss='categorical_crossentropy',
optimizer='adam',
metrics=['accuracy']
)

print(model.summary())

# ======================
# Train
# ======================

model.fit(
X,
y,
epochs=20,
verbose=1
)

seed_text="to be"

next_words=15

for _ in range(next_words):

    token_list=tokenizer.texts_to_sequences(
    [seed_text]
    )[0]

    token_list=pad_sequences(
        [token_list],
        maxlen=max_len-1,
        padding='pre'
    )

    predicted=np.argmax(
        model.predict(
            token_list,
            verbose=0
        ),
        axis=-1
    )

    output_word=""

    for word,index in tokenizer.word_index.items():

        if index==predicted:

            output_word=word
            break

    seed_text+=" "+output_word

print("\nGenerated Text:\n")

print(seed_text)