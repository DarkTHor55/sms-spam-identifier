import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt_tab')
nltk.download('stopwords')
ps=PorterStemmer()


tfidf=pickle.load(open("vectorizer.pkl","rb"))
model=pickle.load(open("model.pkl","rb"))
st.title("Sms Spam Classifier")
input_sms=st.text_area("Enter Your message")
def transform_text(text):
  text=text.lower()#lower case
  text=nltk.word_tokenize(text)#tokenized (['hi','how','are','you'])
  y=[]
  for i in text:# removing special characters
    if i.isalnum():
      y.append(i)

  text=y[:] #text have y data
  y.clear()# y is empty now
  for i in text:
    if i not in stopwords.words('english')and i not in string.punctuation:# if i have punctation( @%^*!()#&^$) or stopwords like is am are on in .... so remove and else append
      y.append(i)

  text=y[:]
  y.clear()
  for i in text:
    y.append(ps.stem(i)) # it help as to remove same words like (love loves and loved will convert into love)

  return " ".join(y)
if st.button("Predict"):

    # preprocess
    transform_sms=transform_text(input_sms)
    # vectorized
    vector_input=tfidf.transform([transform_sms])
    # predict
    result=model.predict(vector_input)[0]
    # display
    if result==1:
        st.header("Spam")
    else:
        st.header("Not Spam")

