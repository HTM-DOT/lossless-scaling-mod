#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "lossless_types.h"

namespace lsmod {

// Rebuilds an LS1 Balanced pass (roles LS1_Balanced_P1..P3) as min16float HLSL with the CNN
// weights read from the shader's own DXBC immediates. P1 is generated on every vendor; P2/P3 only
// when is_intel. Returns false (hlsl/entry empty) when the DXBC does not have the expected shape.
bool TryGenerateLs1BalancedHlsl(ShaderRole role, std::span<const uint8_t> dxbc, bool is_intel,
                                std::string& hlsl, std::string& entry);

} // namespace lsmod
