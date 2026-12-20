<p align="center">
  <a href="https://github.com/yunjingyu/RiT-MTP"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rit-dark.svg">
    <img src="assets/rit-light.svg" width="360" alt="RiT-MTP">
  </picture></a><br>
  <a href="https://github.com/yunjingyu/RiT-MTP">https://github.com/yunjingyu/RiT-MTP</a>
</p>
<p align="center">
  <strong>Qwen4-35B-A3B를 위한 적응형 다중 토큰 예측</strong><br>
  <sub>RiT-MTP 1.0 · C++20 / CUDA · Windows x64 · SM86 · <a href="https://github.com/yunjingyu">BaireDon</a></sub>
</p>
<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="https://github.com/yunjingyu/RiT-MTP/releases/tag/v1.0.0"><strong>SDK 다운로드</strong></a> &nbsp;·&nbsp;
  <a href="BUILD.md">빌드와 연결</a> &nbsp;·&nbsp;
  <a href="native/include/rit_mtp/">API</a> &nbsp;·&nbsp;
  <a href="LICENSE">이용 조건</a>
</p>

RiT-MTP는 본 본 모델이 어떤 제안을 채택했는지에 따라 모델별로 학습합니다.

## 초안이 답변으로 확정되기까지

| 단계 | RiT-MTP가 하는 일 |
|:--|:--|
| [어휘 검색](native/cuda/vocab.cuh) | 모델별 어휘 인덱스에서 다음 토큰 후보를 찾습니다. |
| [후보 채점](native/cuda/mtp_head2.cu) | 엔진에 후보 토큰과 신뢰도를 전달합니다. |
| [길이 선택](native/include/rit_mtp/policy.hpp) | 엔진이 알려 준 검증 비용을 반영해 검증할 초안 길이를 제안합니다. |
| [누적 학습](native/include/rit_mtp/answer.hpp) | 검증 결과를 모델별로 저장해 다음 세션에서도 활용합니다. |

**Basalt Ogre**는 이 라이브러리를 연결해 사용하는 엔진입니다. 모델 실행, 초안 검증, GPU 작업 배분과 비용표는 엔진이 담당합니다. 문맥을 압축하는 **RiT-KV**도 별도로 관리합니다.

## SDK 사용법

[Windows x64 SM86 릴리스](https://github.com/yunjingyu/RiT-MTP/releases/tag/v1.0.0)를 내려받거나 저장소에서 `.\native\build.cmd`로 빌드합니다. `CMAKE_PREFIX_PATH`에 ZIP을 푼 폴더 또는 `native/build/install`을 지정합니다.

```cmake
find_package(RiTMTP 1.0 CONFIG REQUIRED)
target_link_libraries(my_engine PRIVATE RiTMTP::rit_mtp)
```

은닉 차원 2,048의 호환 모델과 모델별 인덱스, 실행 엔진의 연결 코드가 필요합니다. [빌드와 인덱스 생성](BUILD.md) · [한국어 연결 안내](native/README.md)

## RTX 3090에서 K4와 대조한 결과

QB2 R8의 은닉 벡터 **5,415개**를 같은 읽기 전용 학습 자료로 재생했습니다. 기존 Ogre24 K4 결합판과 대조했을 때 초안 토큰 ID, 신뢰도 비트, 다음 초안 생성·검증 제출·접두사 선택 판정에서 **차이가 0건**이었습니다. 이 검사는 분리 전후의 초안 동작을 확인합니다. 전체 생성 속도는 실행 엔진과 작업에 따라 달라집니다.

## 이용 조건과 출처

새로 분리한 RiT-MTP 고유 부분에는 [RiT-MTP Noncommercial Attribution License 1.0](LICENSE)을 적용합니다. 비상업 목적으로 사용할 수 있으며 제공된 로고 원본과 저장소 주소를 함께 표시해야 합니다. 상업 이용에는 사전 서면 허가가 필요합니다. 재배포 시 라이선스, 로고와 고지를 포함하고 수정 내역을 표시하세요.

[기반 코드 고지](LICENSES/Basalt-MIT.txt) · [배포 고지](native/NOTICE) · [외부 라이선스](THIRD_PARTY_LICENSES)

[BaireDon](https://github.com/yunjingyu)이 개발했습니다. Basalt, Basalt-Ampere, Strata, PolyStrata 기여자분들께 감사드립니다. 개발과 문서 작성에 AI 도움을 받았습니다.
