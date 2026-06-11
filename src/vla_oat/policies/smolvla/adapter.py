class SmolVLAOATAdapter:
    """Insertion point for replacing SmolVLA image tokens with OAT tokens."""

    def __init__(self, object_tokenizer):
        self.object_tokenizer = object_tokenizer

    def reduce_image_tokens(self, images, patch_tokens, robot_state=None):
        return self.object_tokenizer.forward(images, patch_tokens, robot_state)
