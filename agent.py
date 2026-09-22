import os
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# 1. Setup local embeddings and LLM (100% Offline)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2", temperature=0)

# 2. Load the confidential local text document
print("Loading confidential company documents...")
doc_path = "Company_Leave_Policy.txt"
loader = TextLoader(doc_path)
docs = loader.load()

# Split the document into chunks for better retrieval
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = text_splitter.split_documents(docs)

# 3. Create a local vector database in memory
print("Indexing documents locally...")
vectorstore = Chroma.from_documents(documents=split_docs, embedding=embeddings)
retriever = vectorstore.as_retriever()

# 4. Define Tools (Tool Use)
@tool
def search_company_policy(query: str) -> str:
    """Use this tool to search the confidential company HR policy documents. 
    Input should be a search query. Always use this to answer HR questions."""
    retrieved_docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

@tool
def calculate_hours(days: int) -> int:
    """Use this tool to calculate total working hours given a number of days. 
    Assumes an 8-hour workday."""
    return int(days) * 8

tools = [search_company_policy, calculate_hours]
llm_with_tools = llm.bind_tools(tools)

# 5. Define Memory (Chat History & Guardrails)
chat_history = [
    SystemMessage(content=(
        "You are an internal AI HR assistant. "
        "When asked about company policies, you MUST strictly use the 'search_company_policy' tool. "
        "If the company information is not found in the policy, you must strictly say 'I am not authorized to answer that.' "
        "However, if the user asks about the conversation history (e.g., 'what was my first question'), you are fully authorized to answer by looking at the chat history. "
        "Do not answer questions outside of HR topics. You also have a 'calculate_hours' tool to convert days to hours."
    ))
]

# 6. Run the interactive multi-step agent loop
print("\n" + "="*50)
print("   OFFLINE AGENT V2 (Memory + Tools + Guardrails)")
print("   100% Local. No data leaves this PC.")
print("="*50)
print("(Type 'exit' to quit)\n")

while True:
    try:
        user_input = input("Employee Question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        print("Agent is thinking...")
        
        # Add user question to memory
        chat_history.append(HumanMessage(content=user_input))
        
        # Step 1: Agent decides what to do (call tools or reply directly)
        response = llm_with_tools.invoke(chat_history)
        chat_history.append(response)
        
        # Step 2: Handle Tool Calls (Multi-step Orchestration)
        if response.tool_calls:
            for tool_call in response.tool_calls:
                print(f"   [System: Agent decided to use tool -> {tool_call['name']}]")
                
                if tool_call['name'] == 'search_company_policy':
                    tool_result = search_company_policy.invoke(tool_call['args'])
                elif tool_call['name'] == 'calculate_hours':
                    tool_result = calculate_hours.invoke(tool_call['args'])
                else:
                    tool_result = "Error: Tool not found."
                
                # Add the tool's result to the agent's memory
                chat_history.append(ToolMessage(content=str(tool_result), tool_call_id=tool_call['id']))
            
            # Step 3: Get final answer from LLM after reading the tool results
            final_response = llm_with_tools.invoke(chat_history)
            chat_history.append(final_response)
            print(f"\nHR Agent: {final_response.content}\n")
            
        else:
            # If no tools were needed, just print the response
            print(f"\nHR Agent: {response.content}\n")
            
        print("-" * 50)
    except Exception as e:
        print(f"\nError: {e}\n")
