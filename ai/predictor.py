
from .kronos_model import KronosModel


class Predictor:
    def __init__(
        self,
        source_path,
        model_path=None,
        tokenizer_path=None,
        device='auto',
        max_context=512
    ):
        self.kronos_model = KronosModel(
            source_path=source_path,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            device=device
        )

        self.predictor = self.kronos_model.kronos_module.KronosPredictor(
            self.kronos_model.model,
            self.kronos_model.tokenizer,
            device=self.kronos_model.device,
            max_context=max_context
        )

    def predict(
        self,
        df,
        x_timestamp,
        y_timestamp,
        pred_len=None,
        T=1.0,
        top_p=0.9,
        sample_count=1
    ):
        if pred_len is None:
            pred_len = len(y_timestamp)

        if pred_len != len(y_timestamp):
            raise ValueError(
                'pred_len must equal the length of y_timestamp'
            )

        result = self.predictor.predict(
            df=df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=T,
            top_p=top_p,
            sample_count=sample_count
        )

        return result

    def get_status(self):
        return self.kronos_model.get_status()

    def unload_model(self):
        self.predictor = None
        self.kronos_model.unload_model()


