A machine-learning application that detects clickbait headlines and helps rewrite them into clearer, more informative, and less sensational headlines.

This project was developed by Team 7 for the Foundations of Artificial Intelligence course.

## Project Overview

Clickbait headlines are designed to attract attention by using exaggerated, misleading, or incomplete language. Although they may increase clicks, they can reduce the credibility and quality of online content.

Our project creates an automated workflow that can:

1. Receive a news headline from the user.
2. Classify the headline as clickbait or non-clickbait.
3. Display the model's prediction.
4. Rewrite the headline when it is identified as clickbait.
5. Recheck the rewritten headline using the trained classifier.

## Project Workflow

```text
User enters a headline
          ↓
Text preprocessing
          ↓
Machine-learning classification
          ↓
 ┌───────────────────────┐
 │ Clickbait detected?   │
 └───────────────────────┘
       ↓ Yes       ↓ No
 AI headline       Display original
 rewriting         prediction
       ↓
Recheck rewritten headline
       ↓
Display final result
