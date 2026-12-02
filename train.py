from analysis_tools.classifier import train_model, MODEL_PATH


if __name__ == '__main__':
    print('Training transaction classifier...')
    print('Validation results on synthetic transaction descriptions:')
    print(train_model())
    print(f'Model saved to {MODEL_PATH}')

