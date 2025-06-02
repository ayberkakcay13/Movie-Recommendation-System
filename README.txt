# Movie Recommendation System

This project provides a Hybrid Movie Recommendation System using both Content-Based and Collaborative Filtering methods.
The project includes Python code, a simple GUI for interaction, and detailed documentation.

---

## Project Structure

```
README.txt                       # Project description and instructions (this file)
proje3.py                       # Main Python script containing recommendation algorithms
gui.py                          # Graphical User Interface (dark theme) using Tkinter
ratings.csv                     # User–movie rating data (MovieLens 25M)
movies.csv                      # Movie metadata (MovieLens 25M)
tags.csv                        # User tags data (MovieLens 25M)
Project_Report.pdf              # Detailed project report
Project_Slides.pdf              # Project presentation slides 
```

---

## Dataset and Kaggle Notebook

* **MovieLens 25M Dataset**
  This dataset contains around 25 million user-movie ratings, metadata for approximately 62,000 movies, and over a million user-generated tags.
  -Dataset Link: https://www.kaggle.com/datasets/garymk/movielens-25m-dataset

* **Kaggle Notebook (Graphical Version)**
  We have a separate graphical notebook on Kaggle. You can run the project there without manually downloading data. It also includes detailed explanations and graphical visualizations.

  -Kaggle Notebook Link:https://www.kaggle.com/code/ekremayberkakay/movie-recommendation-system
---

## How to Run Locally

To run the project on your local computer:

1. **Install Required Libraries**

2. **Ensure Correct Data Files Placement**

   Please verify that the following files:

   * `ratings.csv`
   * `movies.csv`
   * `tags.csv`

   are correctly placed in the **same directory** as the scripts.

3. **Run the GUI Application**

   Start the graphical interface 

   In the GUI:

   * Enter your **User ID**.
   * Type the movie title (autocomplete supported).
   * Select **Top-N recommendations** and choose the recommendation algorithm (**CB**, **CF**, or **Hybrid**).
   * Press **Recommend** to view results.

---

## Project Documentation

* **Detailed Report** (`Project_Report.pdf`): In-depth description of the algorithms and methods used.
* **Presentation Slides** (`Project_Slides.pdf`): Brief visual summary of the project.

---

## Notes

* Using the Kaggle notebook allows immediate interaction with data, including visualizations and comprehensive explanations without local data setup.
* Make sure data file paths are correct when running locally.

---

##  Dependencies

* pandas
* numpy
* scikit-learn
* surprise
* matplotlib
* seaborn
* nltk
* ttkbootstrap
* tkinter (built-in with Python)

---

