import sys
import argparse
import pandas as pd
from sqlalchemy import create_engine


parser = argparse.ArgumentParser(description='Data processing')

parser.add_argument(
    'messages_filepath',
    action='store',
    metavar="['/path/to/messages_data_file.csv']",
    help='Provide the location of the messages.csv file'
)
parser.add_argument(
    'categories_filepath',
    action='store',
    metavar="['/path/to/categories_data_file.csv']",
    help='Provide the location of the categories.csv file'
)
parser.add_argument(
    'database_filepath',
    action='store',
    metavar="['/path/to/database.db']",
    help='Provide the location of the database to store the cleaned data'
)


def load_data(messages_filepath, categories_filepath):
    """
    Load messages and categories datasets and merge them.

    Args:
        messages_filepath (str): Path to messages CSV file
        categories_filepath (str): Path to categories CSV file

    Returns:
        pd.DataFrame: Merged DataFrame
    """
    messages = pd.read_csv(messages_filepath)
    categories = pd.read_csv(categories_filepath)

    # Merge datasets on common id
    df_merged = messages.merge(categories, on='id')

    return df_merged


def clean_data(df):
    """
    Clean and transform the merged dataset.

    Steps:
    - Split categories into separate columns
    - Convert category values to binary
    - Remove duplicates and constant columns

    Args:
        df (pd.DataFrame): Merged DataFrame

    Returns:
        pd.DataFrame: Cleaned DataFrame
    """
    # Split categories into separate columns
    cat = df['categories'].str.split(';', expand=True)

    # Extract column names from first row
    cat.columns = cat.iloc[0].apply(lambda x: x.split('-')[0])

    # Convert category values to numeric (0 or 1)
    for col in cat.columns:
        cat[col] = cat[col].str.split('-').str[1].astype(int)

    # Drop original categories column
    df = df.drop('categories', axis=1)

    # Concatenate original dataframe with new category columns
    df = pd.concat([df, cat], axis=1)

    # Remove duplicate rows
    print(f"{df.duplicated().sum()} duplicated rows will be deleted.")
    df.drop_duplicates(inplace=True)

    # Remove columns with only one unique value
    drops = [col for col in df.columns if df[col].nunique() < 2]
    df.drop(drops, axis=1, inplace=True)

    return df


def save_data(df, database_filepath):
    """
    Save cleaned data to SQLite database.

    Args:
        df (pd.DataFrame): Cleaned DataFrame
        database_filepath (str): Path to SQLite database
    """
    engine = create_engine(f'sqlite:///{database_filepath}')
    df.to_sql('data', engine, index=False, if_exists='replace')


def main():
    if len(sys.argv) == 4:

        messages_filepath, categories_filepath, database_filepath = sys.argv[1:]

        print(
            'Loading data...\n'
            f'    MESSAGES: {messages_filepath}\n'
            f'    CATEGORIES: {categories_filepath}'
        )

        df = load_data(messages_filepath, categories_filepath)

        print('Cleaning data...')
        df = clean_data(df)

        print(f'Saving data...\n    DATABASE: {database_filepath}')
        save_data(df, database_filepath)

        print('Cleaned data saved to database!')

    else:
        print(
            'Please provide the filepaths of the messages and categories '
            'datasets as the first and second argument respectively, as '
            'well as the filepath of the database to save the cleaned data '
            'to as the third argument.\n\n'
            'Example: python process_data.py disaster_messages.csv '
            'disaster_categories.csv DisasterResponse.db'
        )


if __name__ == '__main__':
    main()