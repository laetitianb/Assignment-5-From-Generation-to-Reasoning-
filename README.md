# Assignment 5 — Reinforcement Learning Post-Training and FastAPI Deployment

This project implements reinforcement learning to post-train a simple text-generation model.  
The model is trained to produce answers that start with "That is a great question."  
and end with "let me know if you have any other questions."

Files included:
- Assignment5.ipynb — RL training code
- main.py — FastAPI server
- Dockerfile — container instructions
- rl_trained_text_model.pt — trained RL model
- theory_answers.txt — theory section

How to run:
docker build -t assignment5 .
docker run -p 8000:8000 assignment5

Then open:
http://127.0.0.1:8000/rl_generate
