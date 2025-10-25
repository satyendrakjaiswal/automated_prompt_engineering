# Automated Prompt Engineering (APE) Demo

This project demonstrates **Semantic Prompt Routing** - an intelligent system that automatically selects the most appropriate prompt template based on user queries using vector similarity search.

## 🎯 What is Automated Prompt Engineering?

Automated Prompt Engineering (APE) is a technique where the system intelligently chooses the best prompt for a given task without manual intervention. This demo implements a **Semantic Prompt Router** that:

1. **Stores expert prompts** in a library with descriptive metadata
2. **Creates embeddings** of prompt descriptions using vector search
3. **Routes user queries** to the most semantically similar prompt
4. **Executes** the selected prompt with the provided content

## 🚀 Features

- **Semantic Routing**: Automatically selects prompts based on query intent
- **Multiple Prompt Types**: Supports summarization, sentiment analysis, and action item extraction
- **Vector Search**: Uses FAISS for fast similarity matching
- **LangChain Integration**: Leverages LangChain's LCEL for clean pipeline construction
- **Google Gemini**: Powered by Google's Gemini 2.5-flash model

## 📋 Prerequisites

- Python 3.8+
- Google AI API key
- Virtual environment (recommended)

## 🛠️ Installation

1. **Clone or download** this project
2. **Create virtual environment**:
   ```bash
   python -m venv ape-env
   ```
3. **Activate virtual environment**:
   - Windows: `ape-env\Scripts\activate`
   - macOS/Linux: `source ape-env/bin/activate`
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Set up environment variables**:
   Create a `.env` file with:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## 🎮 Usage

Run the demo:
```bash
python ape_demo.py
```

The demo will run 4 test cases:

### Test 1: Email Summarization
- **Query**: "Wow, this email chain is huge, can you give me the gist?"
- **Routes to**: `summarize_email_prompt`
- **Output**: 3-bullet point summary

### Test 2: Sentiment Analysis  
- **Query**: "This customer sounds really angry, what do you make of this?"
- **Routes to**: `sentiment_analysis_prompt`
- **Output**: Sentiment classification with justification

### Test 3: Action Items (Explicit)
- **Query**: "Can you pull out the action items from these meeting notes?"
- **Routes to**: `extract_action_items_prompt`
- **Output**: Structured list of action items

### Test 4: Action Items (Implicit)
- **Query**: "Can you extract all the action items and tasks from this meeting transcript?"
- **Routes to**: `extract_action_items_prompt`
- **Output**: Action items extracted from conversational text

## 🔧 How It Works

### 1. Prompt Library Setup
```python
prompt_library = [
    {
        "name": "summarize_email_prompt",
        "description": "Use this prompt to summarize a long email thread or document.",
        "template": "You are an expert summarizer..."
    },
    # ... more prompts
]
```

### 2. Vector Store Creation
- Embeds prompt descriptions using `all-MiniLM-L6-v2`
- Creates FAISS index for fast similarity search

### 3. Semantic Routing
- Embeds user query
- Finds most similar prompt description
- Returns corresponding prompt template

### 4. Execution Chain
```python
chain = (
    RunnablePassthrough()
    | RunnableLambda(lambda x: {"prompt": get_prompt(x), "content": x["content"]})
    | (lambda x: x["prompt"].format_prompt(content=x["content"]))
    | llm
    | output_parser
)
```

## 📁 Project Structure

```
Automated_Prompt_Engineering/
├── ape_demo.py           # Main demo script
├── requirements.txt      # Python dependencies
├── .env                 # Environment variables (create this)
├── .gitignore          # Git ignore rules
├── README.md           # This file
└── ape-env/            # Virtual environment (auto-created)
```

## 🔍 Key Components

- **`load_api_key()`**: Loads Google API key from environment
- **`get_expert_prompt_library()`**: Defines the prompt library
- **`create_prompt_router()`**: Creates vector store for routing
- **`route_to_prompt()`**: Performs semantic routing
- **`main()`**: Orchestrates the demo with test cases

## 🎯 Use Cases

This pattern is useful for:
- **Multi-task AI assistants** that need different prompt strategies
- **Content processing pipelines** with various input types  
- **Chatbots** that handle diverse user intents
- **Document analysis** systems with multiple output formats
- **Workflow automation** that adapts to context

## 🔬 Extending the System

To add new prompt types:

1. **Add to prompt library**:
   ```python
   {
       "name": "new_prompt_name",
       "description": "Clear description for semantic matching",
       "template": "Your prompt template with {content} placeholder"
   }
   ```

2. **Recreate vector store** (automatic on restart)
3. **Test with appropriate queries**

## 📝 Notes

- The system rebuilds embeddings on each run (suitable for demos)
- For production, consider persisting the vector store
- Adjust embedding model based on your domain requirements
- Monitor routing accuracy and refine descriptions as needed

## 🤝 Contributing

Feel free to:
- Add new prompt templates
- Improve routing accuracy
- Enhance error handling
- Add more test cases

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.