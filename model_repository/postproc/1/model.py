import triton_python_backend_utils as pb_utils
import numpy as np

class TritonPythonModel:
    def initialize(self, args):
        self.conf_threshold = 0.25

    def execute(self, requests_list):
        responses = []
        for request in requests_list:
            try:
                # Get YOLO raw output
                # Shape: [batch_size, 10, num_detections]
                # Format: [x, y, w, h, score, class0, class1, class2, class3, class4]
                # or could be [x, y, w, h, class0_score, class1_score, ...]
                detection_output = pb_utils.get_input_tensor_by_name(request, "detection_output").as_numpy()
                
                batch_size = detection_output.shape[0]
                is_target_batch = np.zeros((batch_size, 1), dtype=np.int32)
                
                for i in range(batch_size):
                    # detection_output[i] shape: [10, num_detections]
                    # Row 4 is typically the objectness/confidence score
                    # Rows 5-9 are class scores (for 5 classes) or row 4 is max class score
                    detections = detection_output[i]  # [10, num_detections]
                    
                    # Get confidence scores (index 4) or max of class scores (index 5:)
                    if detections.shape[0] >= 5:
                        # Standard YOLO format: conf at index 4, or class scores at 5+
                        conf_scores = detections[4, :]  # objectness scores
                        
                        # Check if any detection exceeds threshold
                        if np.any(conf_scores > self.conf_threshold):
                            is_target_batch[i] = 1
                
                output_tensor = pb_utils.Tensor("IS_TARGET", is_target_batch)
                responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
                
            except Exception as e:
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(e))))
                
        return responses

    def finalize(self):
        pass
