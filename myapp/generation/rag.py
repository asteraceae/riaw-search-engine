import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # take environment variables from .env

DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."
NO_GOOD_PRODUCTS = "There are no good products that fit the request based on the retrieved results."


def call_llm(messages, temperature=None):
    """Send the messages to the Groq API and return the text of the answer."""
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    model_name = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    if temperature is None:
        chat_completion = client.chat.completions.create(messages=messages, model=model_name)
    else:
        chat_completion = client.chat.completions.create(messages=messages, model=model_name, temperature=temperature)
    return chat_completion.choices[0].message.content


class RAGGenerator:
    """Baseline RAG of the course template (we keep it to compare it with our improved version)."""

    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    def generate_response(self, user_query: str, retrieved_results: list, top_N: int = 20) -> str:
        """
        Generate a response using the retrieved search results (only the PID and the title of each product).
        Returns:
            str: the generated suggestion
        """
        try:
            # Format the retrieved results for the prompt
            formatted_results = "\n".join(
                [f"- PID: {res.pid}, Title: {res.title}" for res in retrieved_results[:top_N]]
            )
            prompt = self.PROMPT_TEMPLATE.format(retrieved_results=formatted_results, user_query=user_query)
            return call_llm([{"role": "user", "content": prompt}])
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER


class ImprovedRAGGenerator:
    """
    Our improved RAG. Three improvements over the baseline:
      1. More information about each product (metadata): brand, price, discount, rating, stock and the main
         product details, so the model can compare products and check the user's constraints.
      2. A refined prompt: a system message with strict rules (use only the listed products, cite the PID,
         check each constraint of the request, short answer), the search information, and a low temperature.
      3. Handling of "no good products": no LLM call when the search finds nothing, a warning to the model when
         no product contains all the query words, and a check that every PID in the answer was retrieved.
    """

    SYSTEM_PROMPT = """You are a shopping assistant for a fashion e-commerce website.
You answer ONLY with information from the list of retrieved products that you receive.

Rules:
- Never invent products, prices, ratings or features. Every product that you mention must come from the list, with its PID.
- Check each constraint of the request (type of product, gender, colour, fabric, price, rating). A product that breaks a constraint is not a good match.
- Prefer products that are in stock and have a good rating, if they match the request equally well.
- If no product in the list matches the main type of product that the user wants, write exactly: "{no_good}" and then, in one sentence, say what the results contain instead.
- Be short: at most 120 words. Use plain language.

Answer format:
Summary: <one sentence about what the results contain>
Best product: <PID> - <title> (<price>, <rating>)
Why: <one or two sentences that refer to the constraints of the request>
Alternative: <PID> - <title> - <one short reason> (only if there is a good alternative)
Note: <only if a constraint cannot be satisfied, for example "no product under 300 INR">"""

    def format_product(self, res):
        """One product as a short text line with its metadata."""
        price = "price unknown" if res.selling_price is None else "{:.0f} INR".format(res.selling_price)
        if res.actual_price is not None and res.discount:
            price += " (was {:.0f}, {:.0f}% off)".format(res.actual_price, res.discount)
        rating = "no rating" if res.average_rating is None else "rating {:.1f}/5".format(res.average_rating)
        stock = "OUT OF STOCK" if res.out_of_stock else "in stock"
        details = []
        for key in ["Ideal For", "Color", "Fabric", "Type", "Pattern", "Fit", "Sleeve", "Neck", "Occasion"]:
            if res.product_details and key in res.product_details:
                details.append("{}: {}".format(key, res.product_details[key]))
        line = "- PID: {} | {} | brand: {} | {} | {} | {}".format(
            res.pid, res.title, res.brand or "unknown", price, rating, stock)
        if len(details) > 0:
            line += " | " + ", ".join(details)
        return line

    def build_messages(self, user_query, results, search_info, top_N):
        """Build the system and user messages for the LLM."""
        products = "\n".join([self.format_product(res) for res in results[:top_N]])
        info = "The search engine found {} products; here are the best {} after ranking.".format(
            len(results), min(top_N, len(results)))
        if search_info.get("relaxed"):
            info += (" WARNING: no product contains all the words of the request; these products contain only "
                     "{} of the {} words, so they may not be what the user wants.").format(
                search_info.get("matched_terms"), search_info.get("total_terms"))
        if search_info.get("max_price") is not None:
            info += " The user wants a price of at most {:.0f} INR.".format(search_info["max_price"])
        user_message = "User request: {}\n\nSearch information: {}\n\nRetrieved products:\n{}".format(
            user_query, info, products)
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT.format(no_good=NO_GOOD_PRODUCTS)},
            {"role": "user", "content": user_message},
        ]

    def check_pids(self, answer, results):
        """
        Check that the answer only uses retrieved products.
        Returns the list of PIDs in the answer that were NOT in the retrieved results.
        """
        retrieved = set([res.pid for res in results])
        # This was suggested by Claude
        cited = re.findall(r"\b[A-Z0-9]{16}\b", answer)  # the pids of the dataset have 16 characters
        return [pid for pid in cited if pid not in retrieved]

    def generate_response(self, user_query: str, retrieved_results: list, search_info: dict = None,
                          top_N: int = 10) -> str:
        """
        Generate the summary of the results.

        Argument:
        user_query -- the query of the user
        retrieved_results -- list of ResultItem, already ranked by our search engine
        search_info -- information about the search (num_found, relaxed, matched_terms, total_terms, max_price)
        top_N -- number of products in the prompt (10: enough to compare, and a shorter prompt than 20)
        """
        if search_info is None:
            search_info = {}

        # improvement 3a: nothing retrieved -> no LLM call, no invented products
        if len(retrieved_results) == 0:
            return NO_GOOD_PRODUCTS + " The search engine did not find any product for this request."

        try:
            messages = self.build_messages(user_query, retrieved_results, search_info, top_N)
            answer = call_llm(messages, temperature=0.2)
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER

        # improvement 3c: the answer must not cite products that we did not give to the model
        invented = self.check_pids(answer, retrieved_results[:top_N])
        if len(invented) > 0:
            print("RAG answer cites products that were not retrieved:", invented)
            return (NO_GOOD_PRODUCTS + " (The generated answer mentioned products that are not in the results, "
                                       "so we do not show it.)")
        return answer
