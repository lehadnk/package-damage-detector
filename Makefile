build-image:
	docker buildx build \
	  --platform linux/amd64 \
	  -f inf/Dockerfile \
	  -t registry.k8s.home.lehadnk.com/package-damage-detector-runner:latest \
	  -t registry.k8s.home.lehadnk.com/package-damage-detector-runner:latest \
	  --push \
	  .