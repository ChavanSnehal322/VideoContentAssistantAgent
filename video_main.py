import streamlit as st
import Langchain_helper as lch

#  text wrapping
import textwrap


st.title("Youtube Video Assistant..")

with st.sidebar:

    with st.form(key = 'my_form'):

        llm_api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="Paste your API key here...",
    )

        youtube_url = st.sidebar.text_area(

            label = " What is the Youtube video url ?",
            max_chars=50

        )

        query = st.sidebar.text_area(

            label=" Ask me anything related to he video. ",
            max_chars= 75,
            key= "query"
        )

        submit_button = st.form_submit_button(label='Submit')


if query and youtube_url:

    # check if api exists in input 
    if not llm_api_key:
        st.info("Please enter your Google Gemini API key in the sidebar to continue.")
        st.stop()

    #  creating db from provided url
    db= lch.create_vecto_db_frm_YouTube(youtube_url)

    #  storing the query response
    response, docs = lch.get_response_from_Query(db, query, llm_api_key)

    st.subheader("Answer:")

    #  returning answer in streamlit
    # st.text(textwrap.fill(response, width = 85))
    st.write(response)



