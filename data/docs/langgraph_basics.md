# LangGraph Basics

LangGraph is a Python library for building AI agents as graphs. Each step of the agent is a node, and edges decide which node runs next. It is made by the LangChain team but can be used on its own.

A node is a normal Python function. It receives the current state and returns a dictionary with only the fields it wants to update.

An edge connects two nodes. A conditional edge calls a routing function that looks at the state and returns the name of the next node, which lets the agent make decisions such as looping back or stopping.

State is a shared data structure, usually a TypedDict. Fields can have reducers, such as add_messages, which merge new values into old ones instead of replacing them.

A checkpointer saves the state after every step. With a thread_id, the agent can continue a conversation later and remember earlier turns. MemorySaver keeps state in memory, while SqliteSaver writes it to a database file so it survives a restart.

Tool calling lets a language model choose a function to run and fill in its arguments. The program then runs the function and gives the result back to the model.
