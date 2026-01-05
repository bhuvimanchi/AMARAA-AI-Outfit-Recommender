import streamlit as st
import torch
import clip
from PIL import Image
import os

# --- INITIALIZATION ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

WARDROBE_PATH = "my_wardrobe" # Create this folder and put your images inside

# --- HELPER FUNCTIONS ---
def load_wardrobe():
    """Loads images from the local folder."""
    images = []
    image_paths = []
    for file in os.listdir(WARDROBE_PATH):
        if file.endswith(('png', 'jpg', 'jpeg')):
            path = os.path.join(WARDROBE_PATH, file)
            images.append(preprocess(Image.open(path)).unsqueeze(0).to(device))
            image_paths.append(path)
    return images, image_paths

def get_recommendation(occasion_query):
    """Matches the user query against the wardrobe using CLIP."""
    images, paths = load_wardrobe()
    if not images:
        return None, "Wardrobe is empty! Add images to the 'my_wardrobe' folder."

    # Stack all images into one tensor
    image_input = torch.cat(images)
    
    # Tokenize the user's occasion
    text_input = clip.tokenize([f"an outfit for {occasion_query}"]).to(device)

    with torch.no_grad():
        # Calculate similarity
        logits_per_image, _ = model(image_input, text_input)
        probs = logits_per_image.softmax(dim=0).cpu().numpy()

    # Get the top 3 best matching items
    best_match_indices = probs.flatten().argsort()[-3:][::-1]
    return [paths[i] for i in best_match_indices], None

# --- STREAMLIT UI ---
st.title("👗 AI Personal Stylist")
st.write("Ask me to pick an outfit from your closet!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "images" in message:
            cols = st.columns(3)
            for i, img_path in enumerate(message["images"]):
                cols[i].image(img_path, use_container_width=True)

# Chat input
if prompt := st.chat_input("What is the occasion? (e.g., Casual Friday, Summer Wedding)"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate recommendation
    with st.spinner("Styling your look..."):
        recommended_paths, error = get_recommendation(prompt)

    if error:
        response = error
        images_to_show = []
    else:
        response = f"Based on your wardrobe, here are the best pieces for a **{prompt}**:"
        images_to_show = recommended_paths

    # Add assistant response
    with st.chat_message("assistant"):
        st.markdown(response)
        if images_to_show:
            cols = st.columns(3)
            for i, img_path in enumerate(images_to_show):
                cols[i].image(img_path, use_column_width=True)
    
    st.session_state.messages.append({
        "role": "assistant", 
        "content": response, 
        "images": images_to_show
    })