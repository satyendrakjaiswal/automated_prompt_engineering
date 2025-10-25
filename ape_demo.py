# ape_demo.py

import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

def load_api_key():
    """Loads the Google API key from the .env file."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in .env file. Please add it.")

def get_expert_prompt_library():
    """
    Defines our library of "expert prompts".
    Each prompt has a name, a description (for embedding), and a template.
    """
    return [
        {
            "name": "summarize_email_prompt",
            "description": "Use this prompt to summarize a long email thread or document.",
            "template": """
            You are an expert summarizer. Provide a concise, 3-bullet-point summary
            of the following content:
            
            CONTENT:
            {content}
            
            SUMMARY:
            """
        },
        {
            "name": "sentiment_analysis_prompt",
            "description": "Use this prompt to analyze the sentiment of a customer review or feedback.",
            "template": """
            You are an expert sentiment analyst. Classify the sentiment of the following
            review as 'Positive', 'Negative', or 'Neutral'. Provide a one-sentence
            justification for your choice.
            
            REVIEW:
            {content}
            
            CLASSIFICATION:
            """
        },
        {
            "name": "extract_action_items_prompt",
            "description": "Use this prompt to extract action items, tasks, assignments, and to-dos from meeting notes, conversations, or any text containing work commitments.",
            "template": """
            You are an expert in productivity. Analyze the following meeting notes
            and extract a list of all action items. If no action items are found,
            say "No action items found."
            
            NOTES:
            {content}
            
            ACTION ITEMS:
            """
        }
    ]

def create_prompt_router(prompt_library):
    """
    Creates the semantic search index (vector store) for routing.
    """
    print("Initializing embedding model (all-MiniLM-L6-v2)...")
    # 1. Initialize the embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Extract the descriptions that will be embedded
    prompt_descriptions = [prompt["description"] for prompt in prompt_library]
    
    print("Creating FAISS vector store in-memory...")
    # 3. Create the FAISS vector store from the descriptions
    # This vector store is our "receptionist"
    vector_store = FAISS.from_texts(
        texts=prompt_descriptions,
        embedding=embeddings
    )
    print("Vector store created successfully.")
    return vector_store

def route_to_prompt(user_query, vector_store, prompt_library):
    """
    1. Embeds the user query.
    2. Performs a similarity search to find the best prompt description.
    3. Returns the corresponding prompt template.
    """
    print(f"\nRouting query: \"{user_query}\"")
    
    # 1. Find the single most similar prompt description
    # We use k=1 to get only the best match
    docs = vector_store.similarity_search(user_query, k=1)
    best_match_description = docs[0].page_content
    
    # 2. Find the full prompt details from our library
    for prompt in prompt_library:
        if prompt["description"] == best_match_description:
            print(f"--> Routed to: {prompt['name']}")
            return PromptTemplate.from_template(prompt["template"])
            
    raise Exception("Could not find a matching prompt in the library.")

def main():
    """
    Main function to run the Semantic Prompt Router demo.
    """
    load_api_key()
    
    # --- PHASE 1 & 2: BUILD LIBRARY AND CREATE INDEX ---
    prompt_library = get_expert_prompt_library()
    vector_store = create_prompt_router(prompt_library)
    
    # Initialize the LLM we will use for the *final execution*
    # As requested, using the fast and powerful gemini-2.5-flash
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # --- PHASE 3 & 4: ROUTE AND EXECUTE ---
    
    # We create a function to find the right prompt
    def get_prompt(input_dict):
        return route_to_prompt(input_dict["query"], vector_store, prompt_library)

    # We build a LangChain chain
    # 1. RunnablePassthrough: Passes the original `query` and `content` through.
    # 2. "prompt": This step dynamically selects the prompt using our `get_prompt` function.
    # 3. "llm": The selected prompt is then sent to the LLM.
    # 4. "output_parser": Cleans up the output.
    
    # This is a slightly advanced but powerful LangChain (LCEL) way to build this
    # It dynamically selects a prompt based on one input key ("query")
    # and then formats the prompt with another input key ("content")
    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"prompt": get_prompt(x), "content": x["content"]})
        | (lambda x: x["prompt"].format_prompt(content=x["content"]))
        | llm
        | (lambda x: x.content if hasattr(x, 'content') else str(x))
    )

    # --- TEST 1: SUMMARIZATION TASK ---
    print("\n" + "="*30)
    print("       TEST 1: SUMMARIZATION")
    print("="*30)
    
    query_1 = "Wow, this email chain is huge, can you give me the gist?"
    content_1 = """
    Hi team, to follow up on our Q3 planning, we need to
    confirm the launch date for Project Phoenix. Alice, can you
    sync with marketing? Bob, we need the final budget numbers from you
    by EOD Friday. Carol, please finalize the deployment checklist.
    Let's reconvene next Monday to finalize. Thanks.
    """
    
    response_1 = chain.invoke({"query": query_1, "content": content_1})
    print("\nFinal Output:")
    print(response_1)

    # --- TEST 2: SENTIMENT ANALYSIS TASK ---
    print("\n" + "="*30)
    print("   TEST 2: SENTIMENT ANALYSIS")
    print("="*30)
    
    query_2 = "This customer sounds really angry, what do you make of this?"
    content_2 = """
    I am absolutely furious! I've been a loyal customer for five years,
    and my order arrived two weeks late and completely damaged.
    This is unacceptable, and I demand a full refund immediately!
    """
    
    response_2 = chain.invoke({"query": query_2, "content": content_2})
    print("\nFinal Output:")
    print(response_2)

    # --- TEST 3: ACTION ITEMS EXTRACTION ---
    print("\n" + "="*30)
    print("   TEST 3: ACTION ITEMS EXTRACTION")
    print("="*30)
    
    query_3 = "Can you pull out the action items from these meeting notes?"
    content_3 = """
    Meeting Notes - Project Alpha Review
    Date: October 25, 2025
    
    Discussion Points:
    - Current project status is 70% complete
    - Budget is on track, no overruns expected
    - Marketing team presented the campaign strategy
    - Technical team reported some minor delays in testing
    
    Decisions Made:
    - Launch date moved to December 15th
    - Additional QA resources approved
    
    Action Items:
    - John will coordinate with the QA team by Monday
    - Sarah needs to update the project timeline by Wednesday
    - Marketing team to finalize promotional materials by November 1st
    - Schedule follow-up meeting for November 5th
    - IT department should prepare production environment by November 20th
    """
    
    response_3 = chain.invoke({"query": query_3, "content": content_3})
    print("\nFinal Output:")
    print(response_3)

    # --- TEST 4: IMPLICIT ACTION ITEMS (No explicit "Action Items" section) ---
    print("\n" + "="*30)
    print("   TEST 4: IMPLICIT ACTION ITEMS")
    print("="*30)
    
    query_4 = "Can you extract all the action items and tasks from this meeting transcript?"
    content_4 = """
    Team Standup - October 25, 2025
    
    Mike: "The database migration is almost complete, but I need Tom to review 
    the backup procedures before we go live next week."
    
    Sarah: "The UI mockups are ready. Lisa, could you please validate them 
    with the client by Thursday? Also, we should probably get the development 
    team started on implementation once approved."
    
    Tom: "I'll check the backup procedures. Also, someone needs to update 
    the deployment documentation since we changed the server configuration."
    
    Lisa: "Sure, I can reach out to the client today. By the way, we need 
    to schedule a code review session before deployment. Mike, can you 
    coordinate that?"
    
    Manager: "Great progress everyone. Let's also make sure we have the 
    staging environment tested thoroughly. Sarah, please ensure all test 
    cases are executed by Monday."
    """
    
    response_4 = chain.invoke({"query": query_4, "content": content_4})
    print("\nFinal Output:")
    print(response_4)

if __name__ == "__main__":
    main()