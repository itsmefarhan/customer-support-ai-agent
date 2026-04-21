import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent import app as langgraph_app

st.set_page_config(page_title="Customer Service Agent", page_icon="🤖", layout="centered")

st.title("🤖 Customer Service Agent")
st.markdown("Ask me about our products!")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        # Only show text context, ignore function calls in the UI
        if message.content:
            with st.chat_message("assistant"):
                st.markdown(message.content)
    elif isinstance(message, ToolMessage):
        # We generally hide tool messages or display them creatively
        with st.expander(f"Tool Result: {message.name}", expanded=False):
            st.write(message.content)

# React to user input
if prompt := st.chat_input("What products do you have?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # Add user message to session state
    human_msg = HumanMessage(content=prompt)
    st.session_state.messages.append(human_msg)

    # Process with LangGraph
    with st.spinner("Thinking..."):
        # We pass the entire message history to LangGraph
        result = langgraph_app.invoke({"messages": st.session_state.messages})
        
        # The result includes the updated message history (including tool calls, tool messages, and AI responses)
        new_messages = result['messages']
        
        # Update session state with the new messages
        # We replace the whole history to include intermediate tool steps
        st.session_state.messages = new_messages
        
        # Find the final AI message to display it
        final_message = new_messages[-1]
        if isinstance(final_message, AIMessage) and final_message.content:
            with st.chat_message("assistant"):
                st.markdown(final_message.content)
            
        # If there are intermediate tool messages that weren't printed yet, we could trigger a re-run
        # to ensure they display properly next time. Streamlit automatically reruns the whole script 
        # on st.rerun(), but we just appended them so we can rerun to refresh the UI stack cleanly.
        st.rerun()
