from presence_prediction import presence_prediction

action = "train"  # action to perform (see below)
version = "1"  # local trained version of the model; needed for evaluation


if action == "train":

    test_presence_prediction = presence_prediction(
        model_file="Transformer_V2_regressive",
        data_procurer_file="json_file_procurer",
        data_storage_filename="imputed_54users_filtered.json",
        data_from_storage=True,
        batch_size=10,  # should be adapted to the accelerator
        sequence_size=[
            16,
        ],
        stride_size=1,
        logging_mode="full",  # may be switched to "text" if image generation causes issues on servers
        extrapolation="none",
        epochs=50,
        split=20,
    )

    test_presence_prediction.train()

elif action == "evaluate":

    test_presence_prediction = presence_prediction(
        model_file="Transformer_V2_regressive",
        data_procurer_file="json_file_procurer",
        data_storage_filename="imputed_54users_filtered.json",
        data_from_storage=True,
        sequence_size=[
            16,
        ],
        stride_size=1,
        extrapolation="none",
        version=version,
        split=20,
    )

    # Exemplary settings: window_size_step=sequence_size, window_offset_step=1 (maximum variations), prediction_length_step=1, prediction_length_max=3.
    test_presence_prediction.evaluate(
        window_size_step=16,
        window_offset_step=1,
        prediction_length_step=1,
        prediction_length_max=3,
        show_user_presence_prediction=(16, 1),
        prediction_settings={
            "post_processing": "binary percentage cutoff",
            "post_processing_threshold": 0.5,
            "adjust_data_length": True,
            "prioritize_padding": True,
        },
        evaluation_split="validation",
        user_threshold=1,
        generate_recall=True,
    )
