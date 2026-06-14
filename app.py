import streamlit as st
import tensorflow as tf
import numpy as np
import joblib

@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(tf.keras.layers.Layer):

    def __init__(self,max_len,vocab_size,embed_dim,**kwargs):
        super().__init__(**kwargs)
        self.max_len=max_len
        self.vocab_size=vocab_size
        self.embed_dim=embed_dim
        self.token_embedding=tf.keras.layers.Embedding(vocab_size,embed_dim)
        self.position_embedding=tf.keras.layers.Embedding(max_len,embed_dim)

    def call(self,x):
        positions=tf.range(start=0,limit=tf.shape(x)[-1],delta=1)
        return self.token_embedding(x)+self.position_embedding(positions)

    def get_config(self):
        config=super().get_config()
        config.update({
            "max_len":self.max_len,
            "vocab_size":self.vocab_size,
            "embed_dim":self.embed_dim
        })
        return config


@tf.keras.utils.register_keras_serializable()
class GPTBlock(tf.keras.layers.Layer):

    def __init__(self,embed_dim,dense_dim,num_heads,**kwargs):
        super().__init__(**kwargs)

        self.embed_dim=embed_dim
        self.dense_dim=dense_dim
        self.num_heads=num_heads

        self.attention=tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.ffn=tf.keras.Sequential([
            tf.keras.layers.Dense(dense_dim,activation="relu"),
            tf.keras.layers.Dense(embed_dim)
        ])

        self.norm1=tf.keras.layers.LayerNormalization()
        self.norm2=tf.keras.layers.LayerNormalization()

    def call(self,x):
        att=self.attention(
            query=x,
            value=x,
            key=x,
            use_causal_mask=True
        )

        x=self.norm1(x+att)

        ffn=self.ffn(x)

        return self.norm2(x+ffn)

    def get_config(self):
        config=super().get_config()
        config.update({
            "embed_dim":self.embed_dim,
            "dense_dim":self.dense_dim,
            "num_heads":self.num_heads
        })
        return config


st.set_page_config(
    page_title="GPT Sarcasm Generator",
    page_icon="🤖",
    layout="wide"
)

MAX_LEN=20

@st.cache_resource
def load_artifacts():

    model=tf.keras.models.load_model(
        "gpt_sarcasm.keras",
        custom_objects={
            "PositionalEmbedding":PositionalEmbedding,
            "GPTBlock":GPTBlock
        },
        compile=False
    )

    word_to_idx=joblib.load("word_to_idx.pkl")
    idx_to_word=joblib.load("idx_to_word.pkl")

    return model,word_to_idx,idx_to_word


model,word_to_idx,idx_to_word=load_artifacts()

st.title("🤖 GPT Sarcasm Headlines Generator")

prompt=st.text_input(
    "Enter Prompt",
    "google"
)

num_words=st.slider(
    "Generate Words",
    5,
    50,
    20
)

if st.button("Generate"):

    generated=prompt.lower()

    for _ in range(num_words):

        encoded=[
            word_to_idx.get(word,0)
            for word in generated.split()
        ]

        encoded=encoded[-MAX_LEN:]

        if len(encoded)<MAX_LEN:
            encoded=[0]*(MAX_LEN-len(encoded))+encoded

        x=np.array([encoded])

        preds=model.predict(
            x,
            verbose=0
        )

        current_len=len(generated.split())

        pos=min(
            current_len-1,
            MAX_LEN-1
        )

        probs=preds[0,pos]

        probs=probs/np.sum(probs)

        next_id=np.random.choice(
            len(probs),
            p=probs
        )

        next_word=idx_to_word.get(
            next_id,
            ""
        )

        if next_word=="" or next_word=="[UNK]":
            continue

        generated+=" "+next_word

    st.subheader("Generated Headline")

    st.success(generated)

st.markdown("""
### Model Architecture

- GPT Style Decoder
- Positional Embedding
- Multi Head Self Attention
- Causal Masking
- Feed Forward Network
- Next Word Prediction

### Dataset

Sarcasm Headlines Dataset

### Problem Type

Text Generation / Headline Completion
""")