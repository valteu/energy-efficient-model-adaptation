from enum import StrEnum


class ModelType(StrEnum):
    LORA = "lora"
    FFT = "fft"
    SOUPS_ONE = "soups_one"
    SOUPS_VERA = "soups_vera"
    SOUPS_VERA_A = "soups_vera_a"
    SOUPS_VERA_B = "soups_vera_b"
    LINEAR = "linear"
    CAT = "cat"
    TIES = "ties"
    DARE_TIES = "dare_ties"
    DARE_LINEAR = "dare_linear"
    MAGNITUDE_PRUNE = "magnitude_prune"
    SVD = "svd"
    TIES_SVD = "ties_svd"
    MAGNITUDE_PRUNE_SVD = "magnitude_prune_svd"
    DARE_TIES_SVD = "dare_ties_svd"
    DARE_LINEAR_SVD = "dare_linear_svd"


def get_train_flops(batch, model_type: ModelType) -> float:
    batch_size = batch.shape[0]
    sequence_length = batch.shape[1]
    forward_flops = get_forward_flops(batch_size, sequence_length, model_type)
    if model_type == ModelType.LORA:
        backward_flops = 2504851520.00 * sequence_length * batch_size
        return forward_flops + backward_flops
    elif model_type == ModelType.SOUPS_ONE:
        backward_flops = 2506563648 * batch_size * sequence_length + 224
        return forward_flops + backward_flops
    elif model_type == ModelType.SOUPS_VERA_A:
        backward_flops = 2505266144 * batch_size * sequence_length
        return forward_flops + backward_flops
    elif model_type == ModelType.SOUPS_VERA_B:
        backward_flops = 2506563648 * batch_size * sequence_length + 224
        return forward_flops + backward_flops
    elif model_type == ModelType.SOUPS_VERA:
        backward_flops = 2506773472 * batch_size * sequence_length
        return forward_flops + backward_flops
    elif model_type == ModelType.FFT:
        backward_flops = 4943802434 * batch_size * sequence_length + 262668288
        return forward_flops + backward_flops
    return 0.0


def get_forward_flops(batch_size: int, sequence_lengt: int, model_type: ModelType) -> float:
    if model_type == ModelType.LORA:
        return (2495178881 * batch_size - 96 * (batch_size - 2)) * sequence_lengt + 67584
    elif model_type == ModelType.SOUPS_ONE:
        return (2519230593 * batch_size - 96 * (batch_size - 2)) * sequence_lengt + 67584
    elif model_type == ModelType.SOUPS_VERA_A:
        return (2518480513 * batch_size - 96 * (batch_size - 2)) * sequence_lengt + 67584
    elif model_type == ModelType.SOUPS_VERA_B:
        return (2519230593 * batch_size - 96 * (batch_size - 2)) * sequence_lengt + 67584
    elif model_type == ModelType.SOUPS_VERA:
        return (2519234177 * batch_size - 96 * (batch_size - 2)) * sequence_lengt + 67584
    elif model_type == ModelType.FFT:
        return 2471880737 * batch_size * sequence_lengt + 192 * sequence_lengt + 67584
    return 0.0


def get_generation_flops(in_batch, generated_batch, model_type: ModelType) -> float:
    batch_size = in_batch.shape[0]
    input_sequence = in_batch.shape[1]
    output_sequence = generated_batch.shape[1]
    if model_type == ModelType.LORA:
        return input_sequence * output_sequence * (2495178977 * batch_size + 67585)
    elif model_type == ModelType.SOUPS_ONE:
        return batch_size * (1993894113 * input_sequence + 2519230689 * output_sequence - 1993894113) + 67585 * output_sequence
    elif model_type == ModelType.SOUPS_VERA_A:
        return batch_size * (2518480609 * (output_sequence + input_sequence - 1) - 525336576 * (input_sequence - 1)) + 67585 * output_sequence
    elif model_type == ModelType.SOUPS_VERA_B:
        return batch_size * (1993894113 * input_sequence + 2519230689 * output_sequence - 1993894113) + 67585 * output_sequence
    elif model_type == ModelType.SOUPS_VERA:
        return 1993897697 * batch_size * input_sequence + 2519234273 * batch_size * output_sequence - 1993897697 * batch_size + 67585 * output_sequence
    elif model_type == ModelType.FFT:
        return batch_size * (2471880929 * output_sequence + 1946544353 * (input_sequence - 1)) + 67585 * output_sequence
    return 0.0


def get_merge_flops(model_type: ModelType):
    if model_type == ModelType.CAT:
        return 43515904
    elif model_type == ModelType.DARE_LINEAR:
        return 56360960
    elif model_type == ModelType.DARE_LINEAR_SVD:
        return 68319707136
    elif model_type == ModelType.DARE_TIES:
        return 78905344
    elif model_type == ModelType.DARE_TIES_SVD:
        return 70265864192
    elif model_type == ModelType.LINEAR:
        return 33816576
    elif model_type == ModelType.MAGNITUDE_PRUNE:
        return 56360960
    elif model_type == ModelType.MAGNITUDE_PRUNE_SVD:
        return 68319707136
    elif model_type == ModelType.SVD:
        return 66373550080
    elif model_type == ModelType.TIES:
        return 56360960
    elif model_type == ModelType.TIES_SVD:
        return 70265864192
    else:
        raise ValueError(f"Unknown model type: {model_type}")
