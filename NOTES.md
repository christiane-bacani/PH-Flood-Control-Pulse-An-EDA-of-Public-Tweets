# Types of missing data

| Type | Code | Description |
| --------------------- | ------------ | ----------- |
| Missing completely at random | MCAR | The reason why the value of that variable is missing is completely at a random circumstances |
| Missing at random | MAR | The reason why the value of that variable is missing is related to the other variable in the dataset |
| Missing not at random | MNAR | The reason why the value of that variable is misisng is because of the variable itself (Hidden, Sensitive, or because of value itself) |

---

Imputation strategies:

- Listwise deletion (Low proportion of missing data).
- Deletion of the entire column (ML cases when the ML Model does not care about that variable).
- Fixed value.
- Mean, median, or mode.
- Forward or backward fill (Works well in time-series or ordered data).
- Hot deck imputation (Look for a record in the dataset with the similar characteristics and fill the value based on that).
- Cold deck imputation (Look for a record in another dataset with the similar characteristics and fill the value based on that).
- Machine learning model.

---

- Questions to ask to determine which imputation strategies to use:
    - How important is the missing data?
        - Not important
            - Listwise deletion or deletion of the entire column
        - If the the missing data is huge proportion and it is important then perform imputation
    - How much data is missing?
    - Do I know why the data is missing?

---

- TODO:
    - Get the number of missing values per variable, number of unique values, and number of duplicated values
    - Use Claude to assess the Jupyter Notebook to check the current content of the EDA and give the proper output to that is the most professional output and also ask if it's okay to visualize the data inspection before performing data cleaning, wrangling, and exploratory data analysis.
    - Let LLM explain why specifying more than one variable using pandas in Python needed to be enclose again with square brackets