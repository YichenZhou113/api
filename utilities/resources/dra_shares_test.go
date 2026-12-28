// Copyright 2026 NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

package resources

import (
	"context"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

const (
	shareTestDriver = "gpu.example.com"
	shareTestClass  = "gpu.example.com"
)

type capacityMap = map[resourceapi.QualifiedName]resourceapi.DeviceCapacity

func memoryCapacity(value string, policy *resourceapi.CapacityRequestPolicy) capacityMap {
	return capacityMap{"memory": {Value: resource.MustParse(value), RequestPolicy: policy}}
}

func shareableSlice(pool string, generation int64, devices map[string]capacityMap) *resourceapi.ResourceSlice {
	slice := &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{Name: pool},
		Spec: resourceapi.ResourceSliceSpec{
			Driver:   shareTestDriver,
			NodeName: ptr.To(pool),
			Pool:     resourceapi.ResourcePool{Name: pool, Generation: generation},
		},
	}
	for name, capacity := range devices {
		slice.Spec.Devices = append(slice.Spec.Devices, resourceapi.Device{
			Name: name, AllowMultipleAllocations: ptr.To(true), Capacity: capacity,
		})
	}
	return slice
}

func shareClaim(count int64, requests map[resourceapi.QualifiedName]string, results ...resourceapi.DeviceRequestAllocationResult) *resourceapi.ResourceClaim {
	claim := &resourceapi.ResourceClaim{
		Spec: resourceapi.ResourceClaimSpec{Devices: resourceapi.DeviceClaim{Requests: []resourceapi.DeviceRequest{{
			Name: "gpu",
			Exactly: &resourceapi.ExactDeviceRequest{
				DeviceClassName: shareTestClass,
				AllocationMode:  resourceapi.DeviceAllocationModeExactCount,
				Count:           count,
			},
		}}}},
	}
	if requests != nil {
		capacity := &resourceapi.CapacityRequirements{Requests: map[resourceapi.QualifiedName]resource.Quantity{}}
		for name, value := range requests {
			capacity.Requests[name] = resource.MustParse(value)
		}
		claim.Spec.Devices.Requests[0].Exactly.Capacity = capacity
	}
	if len(results) > 0 {
		claim.Status.Allocation = &resourceapi.AllocationResult{Devices: resourceapi.DeviceAllocationResult{Results: results}}
	}
	return claim
}

func shareResult(pool, device, shareID, memory string) resourceapi.DeviceRequestAllocationResult {
	return resourceapi.DeviceRequestAllocationResult{
		Request: "gpu", Driver: shareTestDriver, Pool: pool, Device: device,
		ShareID:          ptr.To(types.UID(shareID)),
		ConsumedCapacity: map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(memory)},
	}
}

func memoryRequest(value string) map[resourceapi.QualifiedName]string {
	return map[resourceapi.QualifiedName]string{"memory": value}
}

func TestExtractDRAGPUsFromClaims(t *testing.T) {
	capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
		shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": memoryCapacity("48Gi", nil)}),
		shareableSlice("node-b", 1, map[string]capacityMap{"gpu-0": memoryCapacity("24Gi", nil)}),
		shareableSlice("node-c", 1, map[string]capacityMap{"gpu-0": {"cores": {Value: resource.MustParse("100")}}}),
	}, nil, true)
	wholeResult := resourceapi.DeviceRequestAllocationResult{Request: "gpu", Driver: shareTestDriver, Pool: "node-a", Device: "gpu-1"}

	allMode := shareClaim(0, memoryRequest("12Gi"), shareResult("node-a", "gpu-0", "s1", "12Gi"), shareResult("node-b", "gpu-0", "s2", "12Gi"))
	allMode.Spec.Devices.Requests[0].Exactly.AllocationMode = resourceapi.DeviceAllocationModeAll
	admin := shareClaim(1, memoryRequest("12Gi"), shareResult("node-a", "gpu-0", "s1", "12Gi"))
	admin.Spec.Devices.Requests[0].Exactly.AdminAccess = ptr.To(true)
	extended := shareClaim(1, nil, shareResult("node-a", "gpu-0", "s1", "12Gi"))
	extended.Annotations = map[string]string{resourceapi.ExtendedResourceClaimAnnotation: "true"}
	noConsumed := shareResult("node-a", "gpu-0", "s1", "12Gi")
	noConsumed.ConsumedCapacity = nil

	tests := map[string]struct {
		claims     []*resourceapi.ResourceClaim
		capacities *GPUDeviceCapacities
		want       DRAGPUs
	}{
		"whole device, unallocated":     {[]*resourceapi.ResourceClaim{shareClaim(2, nil)}, capacities, DRAGPUs{Devices: 2}},
		"whole device, allocated":       {[]*resourceapi.ResourceClaim{shareClaim(1, nil, wholeResult)}, capacities, DRAGPUs{Devices: 1}},
		"share of a 48Gi device":        {[]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("12Gi"), shareResult("node-a", "gpu-0", "s1", "12Gi"))}, capacities, DRAGPUs{NanoShares: 250_000_000}},
		"same share of a 24Gi device":   {[]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("12Gi"), shareResult("node-b", "gpu-0", "s1", "12Gi"))}, capacities, DRAGPUs{NanoShares: 500_000_000}},
		"consumed more than requested":  {[]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("10Gi"), shareResult("node-a", "gpu-0", "s1", "12Gi"))}, capacities, DRAGPUs{NanoShares: 250_000_000}},
		"share taking the whole memory": {[]*resourceapi.ResourceClaim{shareClaim(1, nil, shareResult("node-a", "gpu-0", "s1", "48Gi"))}, capacities, DRAGPUs{NanoShares: NanoGPUsPerGPU}},
		"two claims": {[]*resourceapi.ResourceClaim{
			shareClaim(1, memoryRequest("12Gi"), shareResult("node-a", "gpu-0", "s1", "12Gi")), shareClaim(1, nil, wholeResult),
		}, capacities, DRAGPUs{Devices: 1, NanoShares: 250_000_000}},
		"All request with shares":          {[]*resourceapi.ResourceClaim{allMode}, capacities, DRAGPUs{NanoShares: 750_000_000}},
		"admin access":                     {[]*resourceapi.ResourceClaim{admin}, capacities, DRAGPUs{}},
		"synthetic extended resource":      {[]*resourceapi.ResourceClaim{extended}, capacities, DRAGPUs{}},
		"share of an unpublished device":   {[]*resourceapi.ResourceClaim{shareClaim(1, nil, shareResult("gone", "gpu-0", "s1", "12Gi"))}, capacities, DRAGPUs{NanoShares: 250_000_000}},
		"share of a device without memory": {[]*resourceapi.ResourceClaim{shareClaim(1, nil, shareResult("node-c", "gpu-0", "s1", "12Gi"))}, capacities, DRAGPUs{NanoShares: NanoGPUsPerGPU}},
		"share without consumed capacity":  {[]*resourceapi.ResourceClaim{shareClaim(1, nil, noConsumed)}, capacities, DRAGPUs{NanoShares: NanoGPUsPerGPU}},
		"share, capacities not known":      {[]*resourceapi.ResourceClaim{shareClaim(1, nil, shareResult("node-a", "gpu-0", "s1", "12Gi"))}, nil, DRAGPUs{NanoShares: NanoGPUsPerGPU}},
		"unallocated: largest device":      {[]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("12Gi"))}, capacities, DRAGPUs{NanoShares: 250_000_000}},
		"unallocated: count":               {[]*resourceapi.ResourceClaim{shareClaim(3, memoryRequest("12Gi"))}, capacities, DRAGPUs{NanoShares: 750_000_000}},
		"unallocated: fits no device":      {[]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("96Gi"))}, capacities, DRAGPUs{Devices: 1}},
		"unallocated: unknown capacity":    {[]*resourceapi.ResourceClaim{shareClaim(1, map[resourceapi.QualifiedName]string{"bandwidth": "1"})}, capacities, DRAGPUs{Devices: 1}},
		"unallocated, capacities unknown":  {[]*resourceapi.ResourceClaim{shareClaim(2, memoryRequest("12Gi"))}, nil, DRAGPUs{Devices: 2}},
		"unallocated: very large count":    {[]*resourceapi.ResourceClaim{shareClaim(math.MaxInt64, memoryRequest("12Gi"))}, capacities, DRAGPUs{NanoShares: math.MaxInt64}},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			got := ExtractDRAGPUsFromClaims(tt.claims, tt.capacities)
			assert.Equal(t, tt.want, got[shareTestClass])
			if tt.want == (DRAGPUs{}) {
				assert.Empty(t, got)
			}
		})
	}
}

// Claims for whole devices must count the same with and without the device capacities.
func TestExtractDRAGPUsFromClaims_WholeDevicesMatchDeviceCount(t *testing.T) {
	capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
		shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": memoryCapacity("48Gi", nil)}),
	}, nil, true)
	claims := []*resourceapi.ResourceClaim{shareClaim(3, nil), shareClaim(0, nil)}
	want := ExtractDRAGPUResourcesFromClaims(claims)
	for _, known := range []*GPUDeviceCapacities{nil, capacities} {
		got := ExtractDRAGPUsFromClaims(claims, known)
		require.Len(t, got, len(want))
		for class, devices := range want {
			assert.Equal(t, DRAGPUs{Devices: devices}, got[class])
		}
	}
}

func TestEstimateShare_RequestPolicy(t *testing.T) {
	validRange := &resourceapi.CapacityRequestPolicy{
		Default: ptr.To(resource.MustParse("4Gi")),
		ValidRange: &resourceapi.CapacityRequestPolicyRange{
			Min: ptr.To(resource.MustParse("4Gi")), Step: ptr.To(resource.MustParse("4Gi")), Max: ptr.To(resource.MustParse("20Gi")),
		},
	}
	validValues := &resourceapi.CapacityRequestPolicy{
		Default:     ptr.To(resource.MustParse("8Gi")),
		ValidValues: []resource.Quantity{resource.MustParse("8Gi"), resource.MustParse("16Gi")},
	}
	tests := map[string]struct {
		policy  *resourceapi.CapacityRequestPolicy
		request string
		want    int64
		found   bool
	}{
		"no policy":                  {nil, "10Gi", 250_000_000, true},
		"range: raised to min":       {validRange, "1Gi", 100_000_000, true},
		"range: rounded up to step":  {validRange, "9Gi", 300_000_000, true},
		"range: already a step":      {validRange, "8Gi", 200_000_000, true},
		"range: above max":           {validRange, "21Gi", 0, false},
		"values: rounded up":         {validValues, "9Gi", 400_000_000, true},
		"values: above largest":      {validValues, "17Gi", 0, false},
		"over the device's capacity": {nil, "41Gi", 0, false},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
				shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", tt.policy)}),
			}, nil, true)
			request := &resourceapi.CapacityRequirements{Requests: map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(tt.request)}}
			for range 2 { // the second call is answered from the cache
				got, found := capacities.estimateShare(request)
				assert.Equal(t, tt.found, found)
				if found {
					assert.Equal(t, tt.want, got)
				}
			}
		})
	}
}

// A request for another capacity still takes memory: the policy's default, or all of it.
func TestEstimateShare_MemoryNotRequested(t *testing.T) {
	cores := resourceapi.DeviceCapacity{Value: resource.MustParse("100")}
	request := map[resourceapi.QualifiedName]string{"cores": "10"}
	withDefault := capacityMap{"cores": cores, "memory": {
		Value: resource.MustParse("40Gi"), RequestPolicy: &resourceapi.CapacityRequestPolicy{Default: ptr.To(resource.MustParse("10Gi"))},
	}}
	for name, tt := range map[string]struct {
		capacity capacityMap
		want     int64
	}{
		"default":    {withDefault, 250_000_000},
		"no default": {capacityMap{"cores": cores, "memory": {Value: resource.MustParse("40Gi")}}, NanoGPUsPerGPU},
		"no memory":  {capacityMap{"cores": cores}, NanoGPUsPerGPU},
	} {
		t.Run(name, func(t *testing.T) {
			capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
				shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": tt.capacity}),
			}, nil, true)
			got := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{shareClaim(1, request)}, capacities)
			assert.Equal(t, DRAGPUs{NanoShares: tt.want}, got[shareTestClass])
		})
	}
}

func TestNewGPUDeviceCapacities(t *testing.T) {
	t.Run("only devices of the scheduler's nodes are used for estimates", func(t *testing.T) {
		large := shareableSlice("large", 1, map[string]capacityMap{"gpu-0": memoryCapacity("80Gi", nil)})
		small := shareableSlice("small", 1, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", nil)})
		capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{large, small},
			func(nodeName string) bool { return nodeName == "small" }, true)

		pending := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("10Gi"))}, capacities)
		assert.Equal(t, 0.25, pending[shareTestClass].GPUs())
		allocated := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{
			shareClaim(1, memoryRequest("10Gi"), shareResult("large", "gpu-0", "s1", "10Gi")),
		}, capacities)
		assert.Equal(t, 0.125, allocated[shareTestClass].GPUs())
	})

	t.Run("devices that are not local to one node are used for estimates", func(t *testing.T) {
		shared := shareableSlice("shared", 1, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", nil)})
		shared.Spec.NodeName = nil
		capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{shared}, func(string) bool { return false }, true)
		got := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("10Gi"))}, capacities)
		assert.Equal(t, 0.25, got[shareTestClass].GPUs())
	})

	t.Run("unallocated claims count as whole devices while shares are disabled", func(t *testing.T) {
		capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
			shareableSlice("node", 1, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", nil)}),
		}, nil, false)
		pending := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("10Gi"))}, capacities)
		assert.Equal(t, DRAGPUs{Devices: 1}, pending[shareTestClass])
		allocated := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{
			shareClaim(1, memoryRequest("10Gi"), shareResult("node", "gpu-0", "s1", "10Gi")),
		}, capacities)
		assert.Equal(t, 0.25, allocated[shareTestClass].GPUs())
	})

	t.Run("the newest pool generation wins in any order", func(t *testing.T) {
		older := shareableSlice("node", 1, map[string]capacityMap{"gpu-0": memoryCapacity("20Gi", nil)})
		newer := shareableSlice("node", 2, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", nil)})
		result := shareResult("node", "gpu-0", "s1", "10Gi")
		for _, resourceSlices := range [][]*resourceapi.ResourceSlice{{older, newer}, {newer, older}} {
			share, isShare := NewGPUDeviceCapacities(resourceSlices, nil, true).AllocatedShare(&result)
			assert.True(t, isShare)
			assert.Equal(t, int64(250_000_000), share)
		}
	})

	t.Run("exclusive devices and other drivers give no estimate", func(t *testing.T) {
		exclusive := shareableSlice("exclusive", 1, map[string]capacityMap{"gpu-0": memoryCapacity("40Gi", nil)})
		exclusive.Spec.Devices[0].AllowMultipleAllocations = nil
		nic := shareableSlice("nic", 1, map[string]capacityMap{"nic-0": memoryCapacity("40Gi", nil)})
		nic.Spec.Driver = "nic.example.com"
		capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{exclusive, nic}, nil, true)
		got := ExtractDRAGPUsFromClaims([]*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("10Gi"))}, capacities)
		assert.Equal(t, DRAGPUs{Devices: 1}, got[shareTestClass])
	})
}

// A driver that restarts takes its devices out of the ResourceSlices while pods still use them. Their
// shares must not grow to whole GPUs.
func TestAllocatedShare_UnpublishedDevice(t *testing.T) {
	otherDriver := shareableSlice("other", 1, map[string]capacityMap{"gpu-0": memoryCapacity("96Gi", nil)})
	otherDriver.Spec.Driver = "gpu.other.com"
	small := shareableSlice("small", 1, map[string]capacityMap{"gpu-0": memoryCapacity("24Gi", nil)})
	large := shareableSlice("large", 1, map[string]capacityMap{"gpu-0": memoryCapacity("48Gi", nil)})
	outOfScope := shareableSlice("out-of-scope", 1, map[string]capacityMap{"gpu-0": memoryCapacity("96Gi", nil)})
	hasNode := func(nodeName string) bool { return nodeName != "out-of-scope" }

	for name, tt := range map[string]struct {
		slices        []*resourceapi.ResourceSlice
		sharesEnabled bool
		want          int64
	}{
		"largest device of the driver":           {[]*resourceapi.ResourceSlice{small, large, otherDriver, outOfScope}, true, 250_000_000},
		"shares disabled since it was allocated": {[]*resourceapi.ResourceSlice{small, large}, false, 250_000_000},
		"no other device of the driver":          {[]*resourceapi.ResourceSlice{otherDriver}, true, NanoGPUsPerGPU},
		"other devices are smaller than the share": {[]*resourceapi.ResourceSlice{
			shareableSlice("tiny", 1, map[string]capacityMap{"gpu-0": memoryCapacity("8Gi", nil)}),
		}, true, NanoGPUsPerGPU},
	} {
		t.Run(name, func(t *testing.T) {
			capacities := NewGPUDeviceCapacities(tt.slices, hasNode, tt.sharesEnabled)
			result := shareResult("gone", "gpu-0", "s1", "12Gi")
			for range 2 { // the second call is answered from the cache
				share, isShare := capacities.AllocatedShare(&result)
				assert.True(t, isShare)
				assert.Equal(t, tt.want, share)
			}
		})
	}
}

func TestUnpublishedDevices(t *testing.T) {
	capacities := NewGPUDeviceCapacities([]*resourceapi.ResourceSlice{
		shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": memoryCapacity("48Gi", nil)}),
	}, nil, true)
	nic := shareResult("gone", "nic-0", "s1", "12Gi")
	nic.Driver = "nic.example.com"
	claims := []*resourceapi.ResourceClaim{
		shareClaim(1, memoryRequest("12Gi")),
		shareClaim(1, nil, shareResult("node-a", "gpu-0", "s1", "12Gi")),
		shareClaim(1, nil, shareResult("gone", "gpu-0", "s1", "12Gi")),
		shareClaim(1, nil, shareResult("gone", "gpu-0", "s2", "12Gi")),
		shareClaim(1, nil, resourceapi.DeviceRequestAllocationResult{Request: "gpu", Driver: shareTestDriver, Pool: "gone", Device: "gpu-1"}),
		shareClaim(1, nil, nic),
	}
	assert.Equal(t, []string{shareTestDriver + "/gone/gpu-0"}, capacities.UnpublishedDevices(claims))
	assert.Empty(t, (*GPUDeviceCapacities)(nil).UnpublishedDevices(claims))
}

func TestShareCapacity_QualifiedName(t *testing.T) {
	memory := resourceapi.DeviceCapacity{Value: resource.MustParse("40Gi")}
	name, _, found := shareCapacity(capacityMap{"b.example.com/memory": memory, "a.example.com/memory": memory, "x/gpumemory": memory})
	assert.True(t, found)
	assert.Equal(t, resourceapi.QualifiedName("a.example.com/memory"), name)

	_, _, found = shareCapacity(capacityMap{"gpumemory": memory})
	assert.False(t, found)
}

func TestNanoRatio(t *testing.T) {
	tests := []struct {
		consumed, total string
		want            int64
	}{
		{"12Gi", "48Gi", 250_000_000},
		{"1", "3", 333_333_333},
		{"8Gi", "23034Mi", 355_648_172},
		{"200m", "1", 200_000_000},
		{"0", "1", 0},
		{"2", "1", NanoGPUsPerGPU},
		{"1", "0", NanoGPUsPerGPU},
		{"4Ei", "7Ei", 571_428_571},
	}
	for _, tt := range tests {
		t.Run(tt.consumed+"/"+tt.total, func(t *testing.T) {
			assert.Equal(t, tt.want, nanoRatio(resource.MustParse(tt.consumed), resource.MustParse(tt.total)))
		})
	}
}

// Shares that fill a device must not add up to more than one GPU, or a queue with a limit of one
// GPU could not use all of it.
func TestNanoRatio_FullDeviceIsAtMostOneGPU(t *testing.T) {
	for parts := int64(1); parts <= 200; parts++ {
		total := resource.NewQuantity(parts*1024*1024, resource.BinarySI)
		sum := parts * nanoRatio(*resource.NewQuantity(1024*1024, resource.BinarySI), *total)
		assert.LessOrEqual(t, sum, NanoGPUsPerGPU, "%d parts", parts)
		assert.Greater(t, sum, NanoGPUsPerGPU-parts, "%d parts", parts)
	}
}

func TestDRAGPUs(t *testing.T) {
	gpus := DRAGPUs{Devices: 1, NanoShares: 250_000_000}
	assert.Equal(t, 1.25, gpus.GPUs())
	quantity := gpus.Quantity()
	assert.Equal(t, "1250m", quantity.String())
	quantity = DRAGPUs{Devices: 2}.Quantity()
	assert.Equal(t, "2", quantity.String())
	assert.Equal(t, DRAGPUs{Devices: math.MaxInt64, NanoShares: 500_000_000},
		DRAGPUs{Devices: math.MaxInt64, NanoShares: 250_000_000}.Add(gpus))
}

func TestFetchGPUDeviceCapacities(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, resourceapi.AddToScheme(scheme))
	require.NoError(t, v1.AddToScheme(scheme))
	inPool := shareableSlice("node-a", 1, map[string]capacityMap{"gpu-0": memoryCapacity("48Gi", nil)})
	otherPool := shareableSlice("node-b", 1, map[string]capacityMap{"gpu-0": memoryCapacity("96Gi", nil)})
	nodeA := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a", Labels: map[string]string{"pool": "a"}}}
	nodeB := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-b", Labels: map[string]string{"pool": "b"}}}
	selector := labels.SelectorFromSet(labels.Set{"pool": "a"})
	lists := 0
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(inPool, otherPool, nodeA, nodeB).WithInterceptorFuncs(interceptor.Funcs{
		List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			lists++
			return c.List(ctx, list, opts...)
		},
	}).Build()
	pending := []*resourceapi.ResourceClaim{shareClaim(1, memoryRequest("12Gi"))}
	allocated := []*resourceapi.ResourceClaim{shareClaim(1, nil, shareResult("node-a", "gpu-0", "s1", "12Gi"))}
	whole := []*resourceapi.ResourceClaim{shareClaim(1, nil)}

	for _, claims := range [][]*resourceapi.ResourceClaim{pending, allocated} {
		capacities, err := FetchGPUDeviceCapacities(context.Background(), claims, kubeClient, "V1", selector, true)
		require.NoError(t, err)
		quantity := DRAGPUResourceList(claims, capacities)[shareTestClass]
		assert.Equal(t, "250m", quantity.String())
	}
	assert.Equal(t, 4, lists)

	for version, claims := range map[string][]*resourceapi.ResourceClaim{"V1": whole, "V1beta1": pending, "": pending} {
		capacities, err := FetchGPUDeviceCapacities(context.Background(), claims, kubeClient, version, selector, true)
		require.NoError(t, err)
		assert.Nil(t, capacities)
	}
	assert.Equal(t, 4, lists, "slices and nodes are only listed when a claim needs them")
}
